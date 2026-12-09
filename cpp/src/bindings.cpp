#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <pybind11/functional.h>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include "zeropawn/stub.h"
#include "zeropawn/game.hpp"
#include "zeropawn/chess_game.hpp"
#include "zeropawn/encoder.hpp"
#include "zeropawn/mcts.hpp"
#include "zeropawn/connect4.hpp"

namespace py = pybind11;

namespace {

// Shared non-finite rejection for every evaluator adapter path (audit
// 2026-11-28 NB-3, extending the L-1 remediation beyond RawBatchEvaluator):
// a NaN prior silently falls through the prior-mask renormalization to the
// uniform fallback (NaN comparisons are false), and a non-finite value
// propagates into SearchResult.root_value and Q comparisons — both corrupt
// search output without any exception. All three paths use these helpers so
// finiteness error semantics are identical (note: extract_1d_policy's
// `strict_float32` parameter intentionally allows `forcecast` on the serial
// path for backward compatibility while batched paths require exact float32).
void validate_finite_policy(const char* what, const std::vector<float>& policy) {
    for (size_t i = 0; i < policy.size(); ++i) {
        if (!std::isfinite(policy[i])) {
            throw std::runtime_error(std::string(what) +
                                     " policy contains a non-finite value (NaN/Inf) at flat index " +
                                     std::to_string(i));
        }
    }
}

void validate_finite_value(const char* what, float value) {
    if (!std::isfinite(value)) {
        throw std::runtime_error(std::string(what) +
                                 " value contains a non-finite value (NaN/Inf)");
    }
}

zeropawn::AbortFn make_abort_fn(const py::object& abort_fn_obj) {
    if (abort_fn_obj.is_none()) {
        return nullptr;
    }
    py::function afn = abort_fn_obj.cast<py::function>();
    return [afn]() -> bool {
        py::gil_scoped_acquire acquire;
        return afn().cast<bool>();
    };
}

// Evaluator state hand-off (audit BIND-02 / ZC-015): the callback gets an owned
// snapshot of the state it is scoring. The old code cast the tree's own Game
// with return_value_policy::reference, so a callback that kept the object read
// node storage the search had already recycled (use-after-free), and a callback
// that mutated it corrupted the live search tree.
py::object evaluator_state_snapshot(const zeropawn::Game& state) {
    std::unique_ptr<zeropawn::Game> copy = state.clone();
    if (!copy) {
        throw std::runtime_error("failed to snapshot evaluator state");
    }
    return py::cast(std::move(copy));
}

std::vector<float> extract_1d_policy(py::handle obj, int num_actions, bool strict_float32) {
    std::vector<float> policy;
    if (py::isinstance<py::array>(obj)) {
        py::array_t<float> arr;
        if (strict_float32) {
            auto raw_arr = obj.cast<py::array>();
            if (!raw_arr.dtype().is(py::dtype::of<float>())) {
                throw py::type_error("Expected float32 numpy array");
            }
            arr = raw_arr.cast<py::array_t<float, py::array::c_style>>();
        } else {
            arr = obj.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
        }
        auto info = arr.request();
        if (info.ndim != 1 || info.shape[0] != static_cast<py::ssize_t>(num_actions)) {
            throw std::runtime_error("evaluator policy size must equal game.num_actions()");
        }
        // Both c_style and c_style|forcecast produce a C-contiguous buffer;
        // retain the stride check as a cheap defensive invariant.
        if (info.strides[0] != static_cast<py::ssize_t>(sizeof(float))) {
            throw std::runtime_error("evaluator policy array must be contiguous");
        }
        const float* ptr = static_cast<const float*>(info.ptr);
        policy.assign(ptr, ptr + arr.size());
    } else {
        policy = obj.cast<std::vector<float>>();
        if (policy.size() != static_cast<size_t>(num_actions)) {
            throw std::runtime_error("evaluator policy size must equal game.num_actions()");
        }
    }
    return policy;
}

}  // namespace

py::array_t<float> py_encode_state(const zeropawn::ChessGame& game) {
    py::array_t<float> result({zeropawn::NUM_PLANES, zeropawn::BOARD_SIZE, zeropawn::BOARD_SIZE});
    py::buffer_info buf = result.request();
    float* ptr = static_cast<float*>(buf.ptr);
    zeropawn::encode_state(game, ptr);
    return result;
}

PYBIND11_MODULE(zeropawn_cpp, m) {
    m.doc() = "ZeroPawn C++ core — board, move gen, MCTS";
    m.def("version", &zeropawn::version, "Return library version string");

    // Game base class
    py::class_<zeropawn::Game, std::unique_ptr<zeropawn::Game>>(m, "Game")
        .def("clone", &zeropawn::Game::clone)
        .def("legal_actions", &zeropawn::Game::legal_actions)
        .def("apply_action", &zeropawn::Game::apply_action, py::arg("action"))
        .def("is_terminal", &zeropawn::Game::is_terminal)
        .def("terminal_value", &zeropawn::Game::terminal_value)
        .def("get_hash", &zeropawn::Game::get_hash)
        .def("num_planes", &zeropawn::Game::num_planes)
        .def("state_size", &zeropawn::Game::state_size)
        .def("num_actions", &zeropawn::Game::num_actions)
        .def("action_to_string", &zeropawn::Game::action_to_string, py::arg("action"))
        .def("string_to_action", &zeropawn::Game::string_to_action, py::arg("uci"));

    // ChessGame class
    py::class_<zeropawn::ChessGame, zeropawn::Game>(m, "ChessGame")
        .def(py::init<>())
        // FEN constructor: raise ValueError on malformed or rule-illegal FENs
        // (e.g. side not to move already in check) instead of silently keeping
        // a start-position board (audit C-1: invalid positions must not be
        // silently transformed into different positions).
        .def(py::init([](const std::string& fen) {
            auto game = std::make_unique<zeropawn::ChessGame>();
            if (!game->set_fen(fen)) {
                throw py::value_error("Invalid or rule-illegal FEN: '" + fen + "'");
            }
            return game;
        }), py::arg("fen"))
        .def("set_fen", &zeropawn::ChessGame::set_fen, py::arg("fen"))
        .def("get_fen", &zeropawn::ChessGame::get_fen)
        .def("legal_moves_uci", &zeropawn::ChessGame::legal_moves_uci)
        .def("is_legal", &zeropawn::ChessGame::is_legal, py::arg("uci"))
        .def("make_move_uci", &zeropawn::ChessGame::make_move_uci, py::arg("uci"))
        .def("unmake_move", &zeropawn::ChessGame::unmake_move)
        .def("get_hash", &zeropawn::ChessGame::get_hash)
        .def("side_to_move", &zeropawn::ChessGame::side_to_move)
        .def("in_check", &zeropawn::ChessGame::in_check)
        .def("is_game_over", &zeropawn::ChessGame::is_game_over)
        .def("is_checkmate", &zeropawn::ChessGame::is_checkmate)
        .def("is_stalemate", &zeropawn::ChessGame::is_stalemate)
        .def("is_repetition", &zeropawn::ChessGame::is_repetition, py::arg("count") = 2)
        .def("is_50_move_rule", &zeropawn::ChessGame::is_50_move_rule)
        .def("is_insufficient_material", &zeropawn::ChessGame::is_insufficient_material)
        .def("half_move_clock", &zeropawn::ChessGame::half_move_clock)
        .def("full_move_number", &zeropawn::ChessGame::full_move_number)
        .def("history_len", &zeropawn::ChessGame::history_len,
             "Number of moves applied to this game (exact ply count)")
        .def("perft", &zeropawn::ChessGame::perft, py::arg("depth"));

    // Connect4 class
    py::class_<zeropawn::Connect4, zeropawn::Game>(m, "Connect4")
        .def(py::init<>())
        .def("current_player", &zeropawn::Connect4::current_player)
        .def("cell", &zeropawn::Connect4::cell, py::arg("r"), py::arg("c"))
        .def("winner", &zeropawn::Connect4::winner)
        .def("encode_state", [](const zeropawn::Connect4& c4) {
            py::array_t<float> res({c4.num_planes(), zeropawn::Connect4::ROWS, zeropawn::Connect4::COLS});
            py::buffer_info buf = res.request();
            c4.encode_state(static_cast<float*>(buf.ptr));
            return res;
        });

    // Encoders
    m.def("encode_state", &py_encode_state, py::arg("game"), "Encode board state to 32x8x8 numpy array");
    m.def("move_to_index", &zeropawn::move_to_index, py::arg("game"), py::arg("uci"), "Encode move to 0..4671 index");
    m.def("index_to_move", &zeropawn::index_to_move, py::arg("game"), py::arg("index"), "Decode index to UCI move");

    // MCTS Config
    py::class_<zeropawn::MCTSConfig>(m, "MCTSConfig")
        .def(py::init<>())
        .def_readwrite("c_puct", &zeropawn::MCTSConfig::c_puct)
        .def_readwrite("adaptive_cpuct", &zeropawn::MCTSConfig::adaptive_cpuct)
        .def_readwrite("cpuct_base", &zeropawn::MCTSConfig::cpuct_base)
        .def_readwrite("cpuct_factor", &zeropawn::MCTSConfig::cpuct_factor)
        .def_readwrite("root_own_cpuct", &zeropawn::MCTSConfig::root_own_cpuct)
        .def_readwrite("cpuct_root", &zeropawn::MCTSConfig::cpuct_root)
        .def_readwrite("fpu_strategy", &zeropawn::MCTSConfig::fpu_strategy)
        .def_readwrite("fpu_value", &zeropawn::MCTSConfig::fpu_value)
        .def_readwrite("dirichlet_alpha", &zeropawn::MCTSConfig::dirichlet_alpha)
        .def_readwrite("dirichlet_weight", &zeropawn::MCTSConfig::dirichlet_weight)
        .def_readwrite("fpu_reduction", &zeropawn::MCTSConfig::fpu_reduction)
        .def_readwrite("virtual_loss", &zeropawn::MCTSConfig::virtual_loss)
        .def_readwrite("add_noise", &zeropawn::MCTSConfig::add_noise)
        .def_readwrite("seed", &zeropawn::MCTSConfig::seed)
        .def_readwrite("reuse_tree", &zeropawn::MCTSConfig::reuse_tree)
        .def_readwrite("max_nodes", &zeropawn::MCTSConfig::max_nodes)
        .def_readwrite("batch_size", &zeropawn::MCTSConfig::batch_size)
        .def_readwrite("nn_cache_cap", &zeropawn::MCTSConfig::nn_cache_cap)
        .def_readwrite("mlh_weight", &zeropawn::MCTSConfig::mlh_weight)
        .def_readwrite("nn_cache_topk", &zeropawn::MCTSConfig::nn_cache_topk);

    // Search Result
    py::class_<zeropawn::SearchResult>(m, "SearchResult")
        .def_readonly("best_action", &zeropawn::SearchResult::best_action)
        .def_readonly("second_best_action", &zeropawn::SearchResult::second_best_action)
        .def_property_readonly("action_visits", [](const zeropawn::SearchResult& r) {
            // Return an owned copy (memcpy) — never a view into C++ memory.
            py::array_t<float> arr(r.action_visits.size());
            if (!r.action_visits.empty()) {
                std::memcpy(arr.mutable_data(), r.action_visits.data(),
                            r.action_visits.size() * sizeof(float));
            }
            return arr;
        })
        .def_property_readonly("action_values", [](const zeropawn::SearchResult& r) {
            // Owned copy of the per-action mean Q (0 for unvisited actions).
            py::array_t<float> arr(r.action_values.size());
            if (!r.action_values.empty()) {
                std::memcpy(arr.mutable_data(), r.action_values.data(),
                            r.action_values.size() * sizeof(float));
            }
            return arr;
        })
        .def_readonly("root_value", &zeropawn::SearchResult::root_value)
        .def_readonly("retained_visits", &zeropawn::SearchResult::retained_visits)
        .def_readonly("new_simulations", &zeropawn::SearchResult::new_simulations)
        .def_readonly("batch_size", &zeropawn::SearchResult::batch_size)
        .def_readonly("max_depth_reached", &zeropawn::SearchResult::max_depth_reached);

    // MCTS Class
    py::class_<zeropawn::MCTS>(m, "MCTS")
        .def(py::init<const zeropawn::MCTSConfig&>(), py::arg("config") = zeropawn::MCTSConfig{})
        .def("clear", &zeropawn::MCTS::clear)
        .def("set_seed", &zeropawn::MCTS::set_seed, py::arg("seed"))
        .def("cache_size", &zeropawn::MCTS::cache_size)
        .def("cache_policy_floats", &zeropawn::MCTS::cache_policy_floats)
        .def("advance_root", py::overload_cast<int, int, const zeropawn::Game&>(&zeropawn::MCTS::advance_root),
             py::arg("my_action"), py::arg("opp_action"), py::arg("new_state"))
        .def("advance_root", py::overload_cast<int, const zeropawn::Game&>(&zeropawn::MCTS::advance_root),
             py::arg("action"), py::arg("new_state"))
        .def("reset_root", &zeropawn::MCTS::reset_root)
        .def("live_node_count", &zeropawn::MCTS::live_node_count)
        .def("has_retained_root", &zeropawn::MCTS::has_retained_root)
        .def("retained_visits", &zeropawn::MCTS::retained_visits)
        .def("total_active_virtual_losses", &zeropawn::MCTS::total_active_virtual_losses)
        .def_static("total_allocated_nodes", &zeropawn::MCTS::total_allocated_nodes)
        .def_static("total_freed_nodes", &zeropawn::MCTS::total_freed_nodes)
        .def_static("reset_node_alloc_stats", &zeropawn::MCTS::reset_node_alloc_stats)
        .def("search", [](zeropawn::MCTS& mcts, const zeropawn::Game& game, int num_simulations,
                          py::function eval_fn, py::object batch_eval_fn = py::none(),
                          py::object abort_fn_obj = py::none(),
                          py::object root_moves_obj = py::none(), int max_depth = 0) {
            if (num_simulations <= 0) {
                throw std::invalid_argument("simulations must be positive");
            }
            // GIL discipline (remediation F-04): every py::object copy below
            // (the abort_fn cast and its by-value lambda capture) happens with
            // the GIL held, and every Python-object local is destroyed after
            // the GIL has been reacquired. The previous implementation used
            // py::call_guard<py::gil_scoped_release>, which released the GIL
            // for the whole body — the afn incref, its capture copy, and the
            // closure/parameter decrefs all ran without the GIL.
            //
            // Lifetime contract (remediation F-06, fixed by ZC-015): the Game
            // handed to the evaluators is an owned snapshot of the scored
            // state, so storing it is safe and mutating it cannot reach the
            // live tree. Callbacks must still not
            // re-enter the owning MCTS (search/search_batched/clear/advance_root),
            // which would use a tree the search still holds raw pointers into
            // (THR-06). Batching note (remediation F-17): with
            // MCTSConfig.batch_size > 1 and no batch_evaluator, each leaf is
            // evaluated individually through `evaluator` (measured ~2x slower
            // than serial on no-op evaluators); pass batch_evaluator for
            // real batched inference or prefer the serial path /
            // search_batched in production.
            zeropawn::AbortFn abort = make_abort_fn(abort_fn_obj);
            zeropawn::Evaluator evaluator = [&eval_fn, &game](const zeropawn::Game& g) -> zeropawn::EvalOut {
                py::gil_scoped_acquire acquire;
                py::object py_state = evaluator_state_snapshot(g);
                py::object res = eval_fn(py_state);
                auto seq = res.cast<py::sequence>();
                if (seq.size() != 2 && seq.size() != 3) {
                    throw std::runtime_error(
                        "evaluator must return (policy, value) or (policy, value, moves_left)");
                }
                zeropawn::EvalOut out;
                out.policy = extract_1d_policy(seq[0], g.num_actions(), false);
                out.value = seq[1].cast<float>();
                if (seq.size() == 3 && !seq[2].is_none()) {
                    out.moves_left = seq[2].cast<float>();
                    if (!std::isfinite(out.moves_left)) {
                        throw std::runtime_error("evaluator moves_left must be finite");
                    }
                }
                validate_finite_policy("evaluator", out.policy);
                validate_finite_value("evaluator", out.value);
                return out;
            };

            zeropawn::BatchEvaluator batch_evaluator = nullptr;
            if (!batch_eval_fn.is_none()) {
                batch_evaluator = [&batch_eval_fn](const std::vector<const zeropawn::Game*>& states)
                    -> std::vector<zeropawn::EvalOut> {
                    py::gil_scoped_acquire acquire;
                    py::list py_games;
                    for (const auto* s : states) {
                        py_games.append(evaluator_state_snapshot(*s));
                    }
                    py::object res = batch_eval_fn(py_games);
                    auto list_res = res.cast<py::list>();
                    if (list_res.size() != states.size()) {
                        throw std::runtime_error("batch_evaluator must return list of same length as input states");
                    }
                    std::vector<zeropawn::EvalOut> out;
                    out.reserve(list_res.size());
                    for (size_t i = 0; i < list_res.size(); ++i) {
                        auto seq = list_res[i].cast<py::sequence>();
                        if (seq.size() != 2 && seq.size() != 3) {
                            throw std::runtime_error(
                                "batch_evaluator element must be (policy, value) or "
                                "(policy, value, moves_left)");
                        }
                        zeropawn::EvalOut element;
                        element.policy =
                            extract_1d_policy(seq[0], states[i]->num_actions(), true);
                        element.value = seq[1].cast<float>();
                        if (seq.size() == 3 && !seq[2].is_none()) {
                            element.moves_left = seq[2].cast<float>();
                            if (!std::isfinite(element.moves_left)) {
                                throw std::runtime_error(
                                    "batch_evaluator moves_left must be finite");
                            }
                        }
                        validate_finite_policy("batch_evaluator element", element.policy);
                        validate_finite_value("batch_evaluator element", element.value);
                        out.push_back(std::move(element));
                    }
                    return out;
                };
            }

            std::vector<int> root_moves;
            if (!root_moves_obj.is_none()) {
                for (py::handle h : root_moves_obj) {
                    root_moves.push_back(h.cast<int>());
                }
            }
            if (max_depth < 0) {
                throw std::invalid_argument("max_depth must be >= 0");
            }

            zeropawn::SearchResult result;
            {
                // Inner release scope: the GIL is dropped only around the
                // core search. Locals holding py::objects (abort, evaluator,
                // batch_evaluator, and the function parameters) are destroyed
                // after this block, with the GIL reacquired.
                py::gil_scoped_release release;
                result = mcts.search(game, num_simulations, evaluator, batch_evaluator, abort,
                                     root_moves, max_depth);
            }
            return result;
        }, py::arg("game"), py::arg("num_simulations"), py::arg("evaluator"),
           py::arg("batch_evaluator") = py::none(), py::arg("abort_fn") = py::none(),
           py::arg("root_moves") = py::none(), py::arg("max_depth") = 0,
           "Run MCTS from `game`. The evaluator receives an owned snapshot of the state\n"
           "it scores: keeping the object is safe, and mutating it cannot reach the live\n"
           "search tree. Callbacks must not re-enter the owning MCTS. With batch_size > 1\n"
           "and no batch_evaluator every\n"
           "leaf is evaluated individually (no batching benefit); pass batch_evaluator for\n"
           "batched inference or use search_batched.")
        .def("search_batched", [](zeropawn::MCTS& mcts, const zeropawn::Game& game, int num_simulations, py::object arg3, py::object arg4, py::object abort_fn_obj = py::none()) {
            // Validation parity with search() (audit 2026-11-28 NB-2): a
            // non-positive simulation budget used to slip through to
            // MCTS::search_batched, whose aggregate() elected the first legal
            // action with an all-zero visit distribution — misleading
            // non-crash output.
            if (num_simulations <= 0) {
                throw std::invalid_argument("simulations must be positive");
            }
            // Legacy search_batched builds a fresh root per call and never
            // touches the retained tree, so a reuse_tree config would be a
            // silent no-op here (audit M-2). Refuse the unsupported
            // combination explicitly; the internal-batched path (search()
            // with config.batch_size > 1) supports subtree reuse.
            if (mcts.get_config().reuse_tree) {
                throw py::value_error(
                    "search_batched does not support reuse_tree=true (legacy batched path builds a "
                    "fresh root per call and silently ignores subtree reuse). Use the internal-batched "
                    "path instead: set MCTSConfig.batch_size > 1 and call search() with the same "
                    "MCTS instance.");
            }
            zeropawn::AbortFn abort = make_abort_fn(abort_fn_obj);
            py::function batch_fn;
            int batch_size = 16;
            // Accept anything integer-like: numpy integer scalars implement
            // __index__ but are not PyLong instances on Windows (np.int64 does
            // not subclass int), and the previous PyLong-only isinstance check
            // rejected them with a TypeError (remediation F-12).
            auto is_int_like = [](py::handle o) -> bool {
                if (py::isinstance<py::int_>(o)) return true;
                if (py::isinstance<py::function>(o) || py::isinstance<py::float_>(o)) return false;
                PyObject* idx = PyNumber_Index(o.ptr());
                if (!idx) {
                    PyErr_Clear();
                    return false;
                }
                Py_DECREF(idx);
                return true;
            };
            auto as_int = [](py::handle o) -> int {
                PyObject* idx = PyNumber_Index(o.ptr());
                if (!idx) throw py::type_error("batch_size must be an integer");
                py::object idx_obj = py::reinterpret_steal<py::object>(idx);
                return idx_obj.cast<int>();
            };
            if (py::isinstance<py::function>(arg3) && is_int_like(arg4)) {
                batch_fn = arg3.cast<py::function>();
                batch_size = as_int(arg4);
            } else if (is_int_like(arg3) && py::isinstance<py::function>(arg4)) {
                batch_size = as_int(arg3);
                batch_fn = arg4.cast<py::function>();
            } else {
                throw py::type_error("search_batched expects (game, num_simulations, batch_size, batch_evaluator) or (game, num_simulations, batch_evaluator, batch_size)");
            }
            if (batch_size <= 0) {
                throw std::invalid_argument("batch_size must be positive");
            }

            int state_size = game.state_size();
            int num_actions = game.num_actions();
            zeropawn::SearchResult result;
            {
                zeropawn::RawBatchEvaluator batch_eval =
                    [&batch_fn, state_size, num_actions](const std::vector<float>& flat, int n)
                    -> std::pair<std::vector<float>, std::vector<float>> {
                    py::gil_scoped_acquire acquire;
                    py::array_t<float> py_planes({n, state_size});
                    std::memcpy(py_planes.mutable_data(), flat.data(),
                                static_cast<size_t>(n) * static_cast<size_t>(state_size) * sizeof(float));

                    py::object py_res = batch_fn(py_planes);
                    auto tuple = py_res.cast<py::tuple>();
                    if (tuple.size() != 2) {
                        throw std::runtime_error("batch_evaluator must return (policy_array, value_array)");
                    }

                    auto require_float32_array = [](py::handle obj) -> py::array_t<float> {
                        if (!py::isinstance<py::array>(obj)) {
                            throw py::type_error("Expected float32 numpy array");
                        }
                        auto arr = obj.cast<py::array>();
                        if (!arr.dtype().is(py::dtype::of<float>())) {
                            throw py::type_error("Expected float32 numpy array");
                        }
                        return arr.cast<py::array_t<float>>();
                    };
                    auto py_policy = require_float32_array(tuple[0]);
                    auto py_vals = require_float32_array(tuple[1]);

                    // Exact shape validation (remediation F-12 for element counts,
                    // strengthened for audit L-1 and ZC-003): the original implementation
                    // min-clamped short outputs and zero-filled the remainder,
                    // silently corrupting priors/values. Element-count equality
                    // alone still accepted transposed / extra-dimension arrays
                    // that satisfy size but violate the (n, num_actions) row-major
                    // contract, so rank, dimensions, and contiguous strides are verified.
                    auto shape_str = [](const py::array_t<float>& a) {
                        std::string s = "(";
                        for (py::ssize_t d = 0; d < a.ndim(); ++d) {
                            s += std::to_string(a.shape(d));
                            if (d + 1 < a.ndim()) s += ", ";
                        }
                        return s + ")";
                    };
                    auto info_policy = py_policy.request();
                    if (info_policy.ndim != 2 || info_policy.shape[0] != n ||
                        info_policy.shape[1] != num_actions) {
                        throw std::runtime_error(
                            "batch_evaluator policy shape must be (" + std::to_string(n) + ", " +
                            std::to_string(num_actions) + "); got " + shape_str(py_policy));
                    }
                    if (info_policy.strides[1] != static_cast<py::ssize_t>(sizeof(float)) ||
                        (n > 1 && info_policy.strides[0] != static_cast<py::ssize_t>(num_actions * sizeof(float)))) {
                        throw std::runtime_error(
                            "batch_evaluator policy array must be C-contiguous row-major with strides (" +
                            std::to_string(num_actions * sizeof(float)) + ", " + std::to_string(sizeof(float)) + ")");
                    }

                    auto info_vals = py_vals.request();
                    if (info_vals.ndim != 1 || info_vals.shape[0] != n) {
                        throw std::runtime_error(
                            "batch_evaluator values shape must be (" + std::to_string(n) +
                            "); got " + shape_str(py_vals));
                    }
                    if (info_vals.strides[0] != static_cast<py::ssize_t>(sizeof(float))) {
                        throw std::runtime_error("batch_evaluator values array must be contiguous");
                    }

                    std::vector<float> policy(static_cast<size_t>(n) * static_cast<size_t>(num_actions));
                    std::memcpy(policy.data(), info_policy.ptr, policy.size() * sizeof(float));

                    std::vector<float> values(static_cast<size_t>(n), 0.0f);
                    std::memcpy(values.data(), info_vals.ptr, values.size() * sizeof(float));

                    // Numeric validity (audit L-1, NB-3): a NaN prior vector silently
                    // falls through the prior-mask renormalization to the uniform
                    // fallback (NaN comparisons are false), and an Inf value
                    // propagates into SearchResult.root_value — both corrupt
                    // search output without any exception.  Reject non-finite
                    // evaluator output explicitly via the shared helper used by
                    // all three adapter paths.
                    validate_finite_policy("batch_evaluator", policy);
                    for (size_t i = 0; i < values.size(); ++i) {
                        validate_finite_value("batch_evaluator", values[i]);
                    }

                    return {std::move(policy), std::move(values)};
                };
                py::gil_scoped_release release;
                result = mcts.search_batched(game, num_simulations, batch_eval, batch_size, abort);
            }
            return result;
        }, py::arg("game"), py::arg("num_simulations"), py::arg("arg3"), py::arg("arg4"),
           py::arg("abort_fn") = py::none(),
           "Run MCTS with flat-plane batched evaluation: batch_evaluator receives an\n"
           "(n, state_size) float32 array and must return (policy (n, num_actions) float32,\n"
           "values (n,) float32) — malformed shapes raise RuntimeError. Builds a fresh\n"
           "local tree (does not touch any retained root); reuse_tree=true is rejected.");
}
