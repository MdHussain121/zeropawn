#include "zeropawn/mcts.hpp"
#include "zeropawn/chess_game.hpp"
#include <chrono>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <cassert>
#include <stdexcept>

namespace zeropawn {

MCTS::Node::Node() {
    alloc_count.fetch_add(1, std::memory_order_relaxed);
}

MCTS::Node::~Node() {
    free_count.fetch_add(1, std::memory_order_relaxed);
}

int64_t MCTS::total_allocated_nodes() {
    return Node::alloc_count.load(std::memory_order_relaxed);
}

int64_t MCTS::total_freed_nodes() {
    return Node::free_count.load(std::memory_order_relaxed);
}

void MCTS::reset_node_alloc_stats() {
    Node::alloc_count.store(0, std::memory_order_relaxed);
    Node::free_count.store(0, std::memory_order_relaxed);
}

MCTS::MCTS(const MCTSConfig& config)
    : config_(config), rng_(config.seed) {
    // Remediation F-11: reject semantically invalid configurations at the
    // single choke point every caller goes through. Previously negative
    // c_puct/virtual_loss/fpu_reduction/dirichlet_weight, batch_size < 1 and
    // max_nodes == 0 were accepted silently (max_nodes == 0 also silently
    // disabled subtree reuse, since any non-empty subtree exceeds the cap).
    // NaN passes every ordered comparison (NaN < 0 is false), so a NaN c_puct
    // silently disabled PUCT and always returned the first legal action (ZC-089).
    if (!std::isfinite(config.c_puct) || config.c_puct < 0.0f) {
        throw std::invalid_argument("MCTSConfig: c_puct must be finite and >= 0");
    }
    if (!std::isfinite(config.dirichlet_alpha) || config.dirichlet_alpha <= 0.0f) {
        throw std::invalid_argument("MCTSConfig: dirichlet_alpha must be finite and > 0");
    }
    if (!std::isfinite(config.dirichlet_weight) || config.dirichlet_weight < 0.0f ||
        config.dirichlet_weight > 1.0f) {
        throw std::invalid_argument("MCTSConfig: dirichlet_weight must be finite and in [0, 1]");
    }
    if (!std::isfinite(config.fpu_reduction) || config.fpu_reduction < 0.0f) {
        throw std::invalid_argument("MCTSConfig: fpu_reduction must be finite and >= 0");
    }
    if (config.virtual_loss < 0) {
        throw std::invalid_argument("MCTSConfig: virtual_loss must be >= 0");
    }
    if (config.batch_size < 1) {
        throw std::invalid_argument("MCTSConfig: batch_size must be >= 1");
    }
    if (config.max_nodes < 1) {
        throw std::invalid_argument(
            "MCTSConfig: max_nodes must be >= 1 (it caps retained subtree reuse)");
    }
    nn_cache_.reserve(10000);
}

MCTS::~MCTS() {
    reset_root();
}

void MCTS::safe_delete_tree(std::unique_ptr<Node>& root) {
    if (!root) return;
    std::vector<std::unique_ptr<Node>> stack;
    stack.push_back(std::move(root));
    while (!stack.empty()) {
        auto curr = std::move(stack.back());
        stack.pop_back();
        for (auto& child : curr->children) {
            if (child) {
                stack.push_back(std::move(child));
            }
        }
    }
}

size_t MCTS::count_nodes(const Node* node) {
    if (!node) return 0;
    size_t count = 0;
    std::vector<const Node*> stack;
    stack.push_back(node);
    while (!stack.empty()) {
        const Node* curr = stack.back();
        stack.pop_back();
        count++;
        for (const auto& child : curr->children) {
            if (child) {
                stack.push_back(child.get());
            }
        }
    }
    return count;
}

size_t MCTS::live_node_count() const {
    return count_nodes(root_.get());
}

int MCTS::total_active_virtual_losses() const {
    if (!root_) return 0;
    int total = 0;
    std::vector<const Node*> stack;
    stack.push_back(root_.get());
    while (!stack.empty()) {
        const Node* curr = stack.back();
        stack.pop_back();
        for (int vl : curr->virtual_losses) {
            total += vl;
        }
        for (const auto& child : curr->children) {
            if (child) {
                stack.push_back(child.get());
            }
        }
    }
    return total;
}

void MCTS::reset_root() {
    safe_delete_tree(root_);
    last_retained_visits_ = 0;
}

void MCTS::clear() {
    nn_cache_.clear();
    nn_cache_lru_.clear();
    reset_root();
}

void MCTS::cache_evict_lru() {
    if (nn_cache_lru_.empty()) return;
    uint64_t victim = nn_cache_lru_.back();
    nn_cache_lru_.pop_back();
    nn_cache_.erase(victim);
}

const MCTS::CachedEval* MCTS::cache_lookup(uint64_t h) {
    auto it = nn_cache_.find(h);
    if (it == nn_cache_.end()) return nullptr;
    // Promote to most-recently-used (splice keeps the list node, no allocation).
    nn_cache_lru_.splice(nn_cache_lru_.begin(), nn_cache_lru_, it->second.lru_it);
    it->second.lru_it = nn_cache_lru_.begin();
    return &it->second;
}

void MCTS::set_seed(uint64_t seed) {
    config_.seed = seed;
    rng_.seed(seed);
}

void MCTS::sample_dirichlet(int k, float alpha, std::vector<float>& out_noise) {
    out_noise.resize(k);
    std::gamma_distribution<float> gamma(alpha, 1.0f);
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        out_noise[i] = gamma(rng_);
        sum += out_noise[i];
    }
    if (sum > 1e-8f) {
        for (int i = 0; i < k; ++i) {
            out_noise[i] /= sum;
        }
    } else {
        std::fill(out_noise.begin(), out_noise.end(), 1.0f / k);
    }
}

MCTS::StateEvalInfo MCTS::extract_state_info(const Game& state) {
    if (const auto* chess = dynamic_cast<const ChessGame*>(&state)) {
        auto info = chess->evaluate_terminal_and_actions();
        return {info.is_terminal, info.terminal_value, std::move(info.legal_actions)};
    }
    StateEvalInfo info;
    info.is_terminal = state.is_terminal();
    if (info.is_terminal) {
        info.terminal_val = state.terminal_value();
        return info;
    }
    info.legal_actions = state.legal_actions();
    if (info.legal_actions.empty()) {
        info.is_terminal = true;
        info.terminal_val = 0.0f;
    }
    return info;
}

std::unique_ptr<MCTS::Node> MCTS::create_node_from_info(
    const Game& state, StateEvalInfo&& info, bool is_root,
    const std::vector<float>& full_policy, float eval_val, float moves_left) {
    auto node = std::make_unique<Node>();
    // Node identity includes draw-relevant history: a tree built for a
    // position must not validate against a transposition with a different
    // halfmove clock / repetition state (SR-02).
    node->state_hash = MCTS::cache_key(state);
    node->legal_actions = std::move(info.legal_actions);
    int k = static_cast<int>(node->legal_actions.size());

    node->priors.resize(k, 0.0f);
    node->visit_counts.resize(k, 0);
    node->total_values.resize(k, 0.0f);
    node->virtual_losses.resize(k, 0);
    node->children.resize(k);

    if (info.is_terminal) {
        node->is_terminal = true;
        node->terminal_val = info.terminal_val;
        return node;
    }

    if (k == 0) {
        node->is_terminal = true;
        node->terminal_val = 0.0f;
        return node;
    }

    // Mask and normalize priors for legal actions
    float p_sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        int a = node->legal_actions[i];
        float p = (a >= 0 && a < static_cast<int>(full_policy.size())) ? full_policy[a] : 0.0f;
        node->priors[i] = p;
        p_sum += p;
    }

    if (p_sum > 1e-8f) {
        for (int i = 0; i < k; ++i) {
            node->priors[i] /= p_sum;
        }
    } else {
        for (int i = 0; i < k; ++i) {
            node->priors[i] = 1.0f / k;
        }
    }

    if (is_root && config_.add_noise && k > 0) {
        std::vector<float> noise;
        sample_dirichlet(k, config_.dirichlet_alpha, noise);
        float eps = config_.dirichlet_weight;
        for (int i = 0; i < k; ++i) {
            node->priors[i] = (1.0f - eps) * node->priors[i] + eps * noise[i];
        }
    }

    node->eval_val = eval_val;
    node->moves_left = moves_left;
    node->scored = true;
    return node;
}

std::unique_ptr<MCTS::Node> MCTS::create_node(const Game& state, bool is_root, const Evaluator& evaluator) {
    StateEvalInfo info = extract_state_info(state);
    if (info.is_terminal) {
        float tv = info.terminal_val;
        return create_node_from_info(state, std::move(info), is_root, {}, tv);
    }

    const uint64_t h = MCTS::cache_key(state);
    const int n_actions = state.num_actions();
    if (const CachedEval* cached = cache_lookup(h)) {
        return create_node_from_info(state, std::move(info), is_root,
                                     cached_policy_full(*cached, n_actions), cached->value,
                                     cached->moves_left);
    }

    auto eval_res = evaluator(state);
    const float eval_val = eval_res.value;
    const float eval_m = eval_res.moves_left;
    cache_insert(h, std::move(eval_res.policy), eval_val, eval_m);
    const CachedEval* cached = cache_lookup(h);
    return create_node_from_info(state, std::move(info), is_root,
                                 cached_policy_full(*cached, n_actions), eval_val, eval_m);
}

int MCTS::select_action(const Node& node, float parent_q, bool is_root) const {
    int k = static_cast<int>(node.legal_actions.size());
    if (k == 0) return -1;

    int total_visits = 0;
    for (int i = 0; i < k; ++i) {
        total_visits += node.visit_counts[i] + node.virtual_losses[i];
    }
    float sqrt_total = std::sqrt(1.0f + static_cast<float>(total_visits));

    // Exploration constant: flat c_puct by default (historical behaviour), or
    // lc0's log schedule when adaptive_cpuct is on. The root may use its own
    // constant (lc0 CPuctAtRoot), which is the knob that matters most in
    // practice: root exploration should not grow with the visit count.
    float c = config_.c_puct;
    if (config_.adaptive_cpuct) {
        const float n_total = static_cast<float>(total_visits);
        c += config_.cpuct_factor *
             std::log((n_total + config_.cpuct_base) / config_.cpuct_base);
    }
    if (is_root && config_.root_own_cpuct) {
        c = config_.cpuct_root;
    }

    int best_idx = 0;
    float best_score = -1e9f;

    for (int i = 0; i < k; ++i) {
        int n = node.visit_counts[i] + node.virtual_losses[i];
        float q;
        if (n > 0) {
            q = (node.total_values[i] - static_cast<float>(node.virtual_losses[i])) / static_cast<float>(n);
        } else if (config_.fpu_strategy == 1) {
            // absolute: a fixed first-play value, independent of the parent.
            q = config_.fpu_value;
        } else if (config_.fpu_strategy == 2) {
            // relative: discount the parent value by a fraction of its magnitude.
            q = parent_q - config_.fpu_value * std::fabs(parent_q);
        } else {
            // reduction (historical default)
            q = parent_q - config_.fpu_reduction;
        }

        float u = c * node.priors[i] * sqrt_total / (1.0f + static_cast<float>(n));
        // Adoption ADP-12: MLH term, opt-in via mlh_weight. Uses the CHILD's own
        // predicted moves left, and decays with visits so it cannot override Q
        // once a child has been explored.
        if (config_.mlh_weight != 0.0f && node.children[i] != nullptr) {
            const float m = node.children[i]->moves_left;
            if (m >= 0.0f) {
                // `m` is the model's moves-left SIGNAL, which is trained on
                // log1p(plies left) (see moves_left_loss), so it is used as-is
                // rather than logged a second time.
                q += config_.mlh_weight * m / (1.0f + static_cast<float>(n));
            }
        }
        float score = q + u;

        if (score > best_score) {
            best_score = score;
            best_idx = i;
        }
    }

    return best_idx;
}

void MCTS::filter_root_moves(const std::vector<int>& allowed) {
    if (!root_ || allowed.empty()) return;
    const size_t k = root_->legal_actions.size();
    std::vector<int> keep;
    keep.reserve(k);
    for (size_t i = 0; i < k; ++i) {
        for (int a : allowed) {
            if (root_->legal_actions[i] == a) {
                keep.push_back(static_cast<int>(i));
                break;
            }
        }
    }
    if (keep.empty()) {
        throw std::invalid_argument("root move filter excludes every legal root move");
    }
    if (keep.size() == k) return;

    std::vector<int> new_legal;
    new_legal.reserve(keep.size());
    for (int i : keep) new_legal.push_back(root_->legal_actions[static_cast<size_t>(i)]);

    std::vector<float> new_priors;
    new_priors.reserve(keep.size());
    for (int i : keep) new_priors.push_back(root_->priors[static_cast<size_t>(i)]);

    std::vector<int> new_visits;
    new_visits.reserve(keep.size());
    for (int i : keep) new_visits.push_back(root_->visit_counts[static_cast<size_t>(i)]);

    std::vector<float> new_values;
    new_values.reserve(keep.size());
    for (int i : keep) new_values.push_back(root_->total_values[static_cast<size_t>(i)]);

    std::vector<int> new_vl;
    new_vl.reserve(keep.size());
    for (int i : keep) new_vl.push_back(root_->virtual_losses[static_cast<size_t>(i)]);

    std::vector<std::unique_ptr<Node>> new_children;
    if (root_->children.size() == k) {
        new_children.reserve(keep.size());
        for (int i : keep) {
            new_children.push_back(std::move(root_->children[static_cast<size_t>(i)]));
        }
    }

    root_->legal_actions = std::move(new_legal);
    root_->priors = std::move(new_priors);
    root_->visit_counts = std::move(new_visits);
    root_->total_values = std::move(new_values);
    root_->virtual_losses = std::move(new_vl);
    root_->children = std::move(new_children);
    // Drop any stale virtual losses removed by the filter, then guarantee
    // index alignment: a child vector that was empty (unexpanded root) is
    // resized to the restricted action count so every index stays valid.
    root_->children.resize(root_->legal_actions.size());
    std::fill(root_->virtual_losses.begin(), root_->virtual_losses.end(), 0);

    // The removed prior mass must not leak: the surviving priors are
    // renormalised over the restricted set so the search sees a distribution.
    float sum = 0.0f;
    for (float p : root_->priors) sum += p;
    if (sum > 1e-8f) {
        for (float& p : root_->priors) p /= sum;
    } else if (!root_->priors.empty()) {
        const float uniform = 1.0f / static_cast<float>(root_->priors.size());
        for (float& p : root_->priors) p = uniform;
    }
}

int MCTS::find_action_index(const Node& node, int action) {
    for (size_t i = 0; i < node.legal_actions.size(); ++i) {
        if (node.legal_actions[i] == action) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

bool MCTS::promote_and_reroot(std::unique_ptr<Node>& target_slot, const Game& new_state) {
    if (!target_slot) {
        reset_root();
        return false;
    }
    Node* target = target_slot.get();
    if (target->state_hash != MCTS::cache_key(new_state) ||
        target->is_terminal != new_state.is_terminal() ||
        target->legal_actions != new_state.legal_actions()) {
        reset_root();
        return false;
    }
    if (count_nodes(target) > config_.max_nodes) {
        reset_root();
        return false;
    }

    std::unique_ptr<Node> new_root = std::move(target_slot);
    std::fill(new_root->virtual_losses.begin(), new_root->virtual_losses.end(), 0);

    if (config_.add_noise && !new_root->legal_actions.empty()) {
        std::vector<float> noise;
        sample_dirichlet(static_cast<int>(new_root->legal_actions.size()), config_.dirichlet_alpha, noise);
        float eps = config_.dirichlet_weight;
        for (size_t i = 0; i < new_root->priors.size(); ++i) {
            new_root->priors[i] = (1.0f - eps) * new_root->priors[i] + eps * noise[i];
        }
    }

    safe_delete_tree(root_);
    root_ = std::move(new_root);
    int retained = 0;
    for (int n : root_->visit_counts) {
        retained += n;
    }
    last_retained_visits_ = retained;
    return true;
}

bool MCTS::advance_root(int my_action, int opp_action, const Game& new_state) {
    if (!config_.reuse_tree || !root_) {
        reset_root();
        return false;
    }

    int my_idx = find_action_index(*root_, my_action);
    if (my_idx < 0 || !root_->children[my_idx]) {
        reset_root();
        return false;
    }
    Node* child = root_->children[my_idx].get();

    int opp_idx = find_action_index(*child, opp_action);
    if (opp_idx < 0) {
        reset_root();
        return false;
    }
    return promote_and_reroot(child->children[opp_idx], new_state);
}

bool MCTS::advance_root(int action, const Game& new_state) {
    if (!config_.reuse_tree || !root_) {
        reset_root();
        return false;
    }

    int idx = find_action_index(*root_, action);
    if (idx < 0) {
        reset_root();
        return false;
    }
    return promote_and_reroot(root_->children[idx], new_state);
}

SearchResult MCTS::search(const Game& root_state, int num_simulations,
                          const Evaluator& evaluator, const BatchEvaluator& batch_evaluator,
                          const AbortFn& abort_fn, const std::vector<int>& root_moves,
                          int max_tree_depth) {
    if (is_searching_) {
        throw std::runtime_error("MCTS re-entrancy not allowed");
    }
    is_searching_ = true;
    struct Guard {
        MCTS* mcts;
        Guard(MCTS* m) : mcts(m) {}
        ~Guard() { mcts->is_searching_ = false; }
    } g(this);

    SearchResult result;
    result.action_visits.resize(root_state.num_actions(), 0.0f);
    result.batch_size = config_.batch_size;

    int retained_visits = 0;
    max_depth_reached_ = 0;
    if (!root_moves.empty() && root_ != nullptr) {
        // A restricted root set is per-search and may not match the retained
        // tree's child set; discard the tree instead of filtering it.
        reset_root();
    }
    if (config_.reuse_tree && root_ != nullptr) {
        // Validate that retained root_ matches root_state
        if (root_->state_hash != MCTS::cache_key(root_state) ||
            root_->is_terminal != root_state.is_terminal() ||
            root_->legal_actions != root_state.legal_actions() ||
            live_node_count() > config_.max_nodes) {
            reset_root();
        } else {
            for (int n : root_->visit_counts) {
                retained_visits += n;
            }
        }
    } else if (!config_.reuse_tree) {
        reset_root();
    }

    if (!root_) {
        root_ = create_node(root_state, true, evaluator);
    }

    if (!root_moves.empty()) {
        filter_root_moves(root_moves);
    }

    int num_legal = static_cast<int>(root_->legal_actions.size());
    if (num_legal == 0 || root_->is_terminal) {
        result.action_values.assign(root_state.num_actions(), 0.0f);
        result.root_value = root_->terminal_val;
        result.retained_visits = retained_visits;
        result.new_simulations = 0;
        last_retained_visits_ = retained_visits;
        if (!config_.reuse_tree) {
            reset_root();
        }
        return result;
    }

    int sims_performed_total = 0;
    if (config_.batch_size <= 1) {
        // Serial simulation path (exact baseline implementation)
        struct SimulationVirtualLossGuard {
            std::vector<std::pair<Node*, int>>& search_path;
            int virtual_loss;
            bool committed = false;

            SimulationVirtualLossGuard(std::vector<std::pair<Node*, int>>& path, int vl)
                : search_path(path), virtual_loss(vl) {}

            ~SimulationVirtualLossGuard() {
                if (!committed) {
                    for (auto& step : search_path) {
                        step.first->virtual_losses[step.second] -= virtual_loss;
                    }
                }
            }
        };

        try {
            int sims_performed = 0;
            // S5-02: the abort poll must be wall-clock based in addition to the
            // simulation quantum. A sim-count quantum alone let `go movetime
            // 500` overshoot to 11.8-21 s and `stop` latency reach 21 s at slow
            // (CPU) sim rates, because 32 fresh leaf evaluations can take
            // 4-20 s on a contended host. A >=1 ms wall-clock interval bounds
            // the deadline/stop overshoot to milliseconds at any sim rate; the
            // predicate itself is a nanosecond-scale Python flag check behind
            // one GIL acquisition, so the extra poll frequency is negligible.
            auto last_abort_poll = std::chrono::steady_clock::now();
            for (int sim = 0; sim < num_simulations; ++sim) {
                // Poll the abort predicate periodically (every 32 simulations
                // or at least once per millisecond, whichever comes first) so
                // UCI clock deadlines and stop requests are honored during the
                // search instead of only after it.
                auto now_poll = std::chrono::steady_clock::now();
                if (abort_fn && (((sim % 32) == 0) ||
                                 (now_poll - last_abort_poll) >= std::chrono::milliseconds(1))) {
                    last_abort_poll = now_poll;
                    if (abort_fn()) {
                        break;
                    }
                }
                Node* curr_node = root_.get();
                auto sim_state = root_state.clone();
                std::vector<std::pair<Node*, int>> search_path;
                SimulationVirtualLossGuard vl_guard(search_path, config_.virtual_loss);
                // Root FPU: parent_q starts at root_->eval_val so unvisited
                // root children score (root_eval - fpu_reduction) + U.
                // At every deeper level parent_q is the negated mean action
                // value of the visited child (-Q_child).
                float parent_q = root_->eval_val;

                // Selection
                while (!curr_node->is_terminal && curr_node->legal_actions.size() > 0) {
                    // `go depth N`: stop descending at the cap. The node reached
                    // so far becomes the leaf, so the cap bounds tree growth
                    // rather than silently redirecting visits elsewhere.
                    if (max_tree_depth > 0 &&
                        static_cast<int>(search_path.size()) >= max_tree_depth) {
                        break;
                    }
                    int action_idx = select_action(*curr_node, parent_q, curr_node == root_.get());
                    if (action_idx < 0) break;

                    search_path.push_back({curr_node, action_idx});
                    if (static_cast<int>(search_path.size()) > max_depth_reached_) {
                        max_depth_reached_ = static_cast<int>(search_path.size());
                    }
                    curr_node->virtual_losses[action_idx] += config_.virtual_loss;

                    // Parent Q for next level (inverted for opponent perspective)
                    int n = curr_node->visit_counts[action_idx];
                    if (n > 0) {
                        parent_q = -(curr_node->total_values[action_idx] / static_cast<float>(n));
                    }

                    int action = curr_node->legal_actions[action_idx];
                    sim_state->apply_action(action);

                    if (!curr_node->children[action_idx]) {
                        // Expansion: create child node and stop selection
                        curr_node->children[action_idx] = create_node(*sim_state, false, evaluator);
                        curr_node = curr_node->children[action_idx].get();
                        break;
                    } else {
                        curr_node = curr_node->children[action_idx].get();
                    }
                }

                // Evaluation value at leaf
                float leaf_val = curr_node->is_terminal ? curr_node->terminal_val : curr_node->eval_val;

                // Backpropagation: value flips perspective at each step
                float v = leaf_val;
                for (int i = static_cast<int>(search_path.size()) - 1; i >= 0; --i) {
                    Node* node = search_path[i].first;
                    int act_idx = search_path[i].second;

                    node->virtual_losses[act_idx] -= config_.virtual_loss;
                    v = -v; // In zero-sum game, value for player making action is opponent's negative
                    node->total_values[act_idx] += v;
                    node->visit_counts[act_idx] += 1;
                }
                vl_guard.committed = true;
                ++sims_performed;
            }
            sims_performed_total = sims_performed;
        } catch (...) {
            if (!config_.reuse_tree) {
                reset_root();
            }
            throw;
        }
    } else {
        // Batched simulation path
        BatchEvaluator effective_batch_eval = batch_evaluator;
        if (!effective_batch_eval) {
            effective_batch_eval = [&evaluator](const std::vector<const Game*>& states) {
                std::vector<EvalOut> out;
                out.reserve(states.size());
                for (const auto* s : states) {
                    out.push_back(evaluator(*s));
                }
                return out;
            };
        }

        struct Candidate {
            std::vector<std::pair<Node*, int>> search_path;
            std::unique_ptr<Game> sim_state;
            Node* parent_node = nullptr;
            int action_idx = -1;
            bool needs_eval = false;
            float leaf_val = 0.0f;
            // Adoption ADP-12: moves left for this candidate's leaf (<0 unknown).
            float leaf_m = -1.0f;
            // Policy/value captured at gather time. A cache hit must be held
            // until the child is constructed: later insertions in this batch may
            // evict the entry, and re-looking it up then silently fell back to
            // uniform priors (ZC-053).
            std::vector<float> cached_policy;
            StateEvalInfo leaf_info;
        };

        struct BatchVirtualLossGuard {
            std::vector<Candidate>& candidates;
            std::vector<std::vector<std::pair<Node*, int>>>& collided_paths;
            int virtual_loss;
            bool committed = false;

            BatchVirtualLossGuard(
                std::vector<Candidate>& cands,
                std::vector<std::vector<std::pair<Node*, int>>>& collided,
                int vl)
                : candidates(cands), collided_paths(collided), virtual_loss(vl) {}

            ~BatchVirtualLossGuard() {
                if (!committed) {
                    for (auto& cand : candidates) {
                        for (auto& step : cand.search_path) {
                            step.first->virtual_losses[step.second] -= virtual_loss;
                        }
                    }
                    for (auto& path : collided_paths) {
                        for (auto& step : path) {
                            step.first->virtual_losses[step.second] -= virtual_loss;
                        }
                    }
                }
            }
        };

        int sims_done = 0;
        try {
            auto last_abort_poll = std::chrono::steady_clock::now();
            int batch_iter = 0;
            while (sims_done < num_simulations) {
                // Abort polling with wall-clock check and iteration interval (ZC-226)
                batch_iter++;
                auto now_poll = std::chrono::steady_clock::now();
                if (abort_fn && (((batch_iter % 10) == 0) ||
                                 (now_poll - last_abort_poll) >= std::chrono::milliseconds(1))) {
                    last_abort_poll = now_poll;
                    if (abort_fn()) {
                        break;
                    }
                }
                int target_batch = std::min(config_.batch_size, num_simulations - sims_done);
                std::vector<Candidate> candidates;
                candidates.reserve(target_batch);
                std::vector<std::vector<std::pair<Node*, int>>> collided_paths;
                BatchVirtualLossGuard vl_guard(candidates, collided_paths, config_.virtual_loss);

                std::vector<std::pair<Node*, int>> pending_expansions;
                int collisions = 0;
                const int max_collisions = std::max(1, target_batch);

                while (static_cast<int>(candidates.size()) < target_batch && collisions < max_collisions) {
                    Candidate cand;
                    // Per-candidate RAII guard: apply_action / extract_state_info
                    // may throw mid-gather, before the candidate joins the batch
                    // (and thus BatchVirtualLossGuard). Without this, those
                    // virtual losses leaked (ZC-140).
                    struct CandidateVirtualLossGuard {
                        std::vector<std::pair<Node*, int>>& path;
                        int virtual_loss;
                        bool released = false;
                        CandidateVirtualLossGuard(std::vector<std::pair<Node*, int>>& p, int vl)
                            : path(p), virtual_loss(vl) {}
                        ~CandidateVirtualLossGuard() {
                            if (released) return;
                            for (auto& step : path) {
                                step.first->virtual_losses[step.second] -= virtual_loss;
                            }
                        }
                    } cand_vl_guard(cand.search_path, config_.virtual_loss);
                    cand.sim_state = root_state.clone();
                    Node* curr_node = root_.get();
                    float parent_q = root_->eval_val;
                    bool collided = false;

                    while (!curr_node->is_terminal && !curr_node->legal_actions.empty()) {
                        // Entering an unscored node means its NN evaluation is
                        // still pending in this batch: descending would use
                        // placeholder uniform priors (ZC-054).
                        if (!curr_node->scored && curr_node != root_.get()) {
                            ++unscored_descents_;
                        }
                        if (max_tree_depth > 0 &&
                            static_cast<int>(cand.search_path.size()) >= max_tree_depth) {
                            break;
                        }
                        int action_idx = select_action(*curr_node, parent_q, curr_node == root_.get());
                        if (action_idx < 0) break;

                        cand.search_path.push_back({curr_node, action_idx});
                        if (static_cast<int>(cand.search_path.size()) > max_depth_reached_) {
                            max_depth_reached_ = static_cast<int>(cand.search_path.size());
                        }
                        curr_node->virtual_losses[action_idx] += config_.virtual_loss;

                        int n = curr_node->visit_counts[action_idx];
                        if (n > 0) {
                            parent_q = -(curr_node->total_values[action_idx] / static_cast<float>(n));
                        }

                        int action = curr_node->legal_actions[action_idx];
                        cand.sim_state->apply_action(action);

                        if (!curr_node->children[action_idx]) {
                            // Check collision with already pending expansion in this batch
                            for (const auto& p : pending_expansions) {
                                if (p.first == curr_node && p.second == action_idx) {
                                    collided = true;
                                    break;
                                }
                            }
                            if (collided) {
                                // Keep virtual loss active for the remainder of batch gathering
                                // so subsequent rollouts steer to other branches; revert after loop.
                                cand_vl_guard.released = true;
                                collided_paths.push_back(std::move(cand.search_path));
                                break;
                            }

                            pending_expansions.push_back({curr_node, action_idx});
                            cand.parent_node = curr_node;
                            cand.action_idx = action_idx;

                            cand.leaf_info = extract_state_info(*cand.sim_state);
                            if (cand.leaf_info.is_terminal) {
                                cand.needs_eval = false;
                                cand.leaf_val = cand.leaf_info.terminal_val;
                            } else {
                                const uint64_t h = MCTS::cache_key(*cand.sim_state);
                                if (const CachedEval* cached = cache_lookup(h)) {
                                    cand.needs_eval = false;
                                    cand.leaf_val = cached->value;
                                    cand.leaf_m = cached->moves_left;
                                    cand.cached_policy = cached_policy_full(
                                        *cached, cand.sim_state->num_actions());
                                    ++gather_cache_hits_;
                                } else {
                                    cand.needs_eval = true;
                                }
                            }
                            break;
                        } else {
                            curr_node = curr_node->children[action_idx].get();
                        }
                    }

                    if (collided) {
                        ++collisions;
                        continue;
                    }

                    if (cand.parent_node == nullptr) {
                        cand.needs_eval = false;
                        cand.leaf_val = curr_node->terminal_val;
                    }

                    cand_vl_guard.released = true;
                    candidates.push_back(std::move(cand));
                }

                // Revert virtual losses from any collided rollouts before evaluation/backup.
                for (auto& path : collided_paths) {
                    for (auto& step : path) {
                        step.first->virtual_losses[step.second] -= config_.virtual_loss;
                    }
                }
                collided_paths.clear();

                // Diagnostic (ZC-053): drop every gathered cache hit just before
                // construction. Nothing in this batch can re-insert those keys:
                // a state that hit the cache during this gather is not a leaf of
                // it, so the insert loop below cannot contain it.
                if (debug_evict_gathered_hits_) {
                    for (auto& cand : candidates) {
                        if (!cand.needs_eval && cand.parent_node != nullptr) {
                            evict_cached_key(MCTS::cache_key(*cand.sim_state));
                        }
                    }
                }

                if (candidates.empty()) {
                    break;
                }

                std::vector<const Game*> eval_states;
                std::vector<size_t> eval_indices;
                for (size_t i = 0; i < candidates.size(); ++i) {
                    if (candidates[i].needs_eval) {
                        eval_states.push_back(candidates[i].sim_state.get());
                        eval_indices.push_back(i);
                    }
                }

                if (!eval_states.empty()) {
                    auto batch_results = effective_batch_eval(eval_states);
                    if (batch_results.size() != eval_states.size()) {
                        throw std::runtime_error("batch_evaluator returned vector of wrong size");
                    }
                    for (size_t k = 0; k < eval_states.size(); ++k) {
                        size_t cand_idx = eval_indices[k];
                        Candidate& cand = candidates[cand_idx];
                        auto& eval_res = batch_results[k];
                        cand.leaf_val = eval_res.value;
                        cand.leaf_m = eval_res.moves_left;

                        const uint64_t h = MCTS::cache_key(*cand.sim_state);
                        cand.parent_node->children[cand.action_idx] = create_node_from_info(
                            *cand.sim_state, std::move(cand.leaf_info), false, eval_res.policy,
                            cand.leaf_val, cand.leaf_m
                        );
                        cache_insert(h, std::move(eval_res.policy), cand.leaf_val, cand.leaf_m);
                    }
                }

                for (auto& cand : candidates) {
                    if (!cand.needs_eval && cand.parent_node != nullptr) {
                        if (cand.leaf_info.is_terminal) {
                            cand.parent_node->children[cand.action_idx] = create_node_from_info(
                                *cand.sim_state, std::move(cand.leaf_info), false, {}, cand.leaf_val
                            );
                        } else {
                            // Use the policy captured at gather time; the cache
                            // entry may have been evicted by this batch's own
                            // insertions (ZC-053).
                            if (nn_cache_.find(MCTS::cache_key(*cand.sim_state)) == nn_cache_.end()) {
                                ++gather_hits_evicted_;
                            }
                            cand.parent_node->children[cand.action_idx] = create_node_from_info(
                                *cand.sim_state, std::move(cand.leaf_info), false,
                                cand.cached_policy, cand.leaf_val, cand.leaf_m
                            );
                        }
                    }
                }

                for (auto& cand : candidates) {
                    float v = cand.leaf_val;
                    for (int i = static_cast<int>(cand.search_path.size()) - 1; i >= 0; --i) {
                        Node* node = cand.search_path[i].first;
                        int act_idx = cand.search_path[i].second;

                        node->virtual_losses[act_idx] -= config_.virtual_loss;
                        v = -v;
                        node->total_values[act_idx] += v;
                        node->visit_counts[act_idx] += 1;
                    }
                }

                vl_guard.committed = true;
                sims_done += static_cast<int>(candidates.size());
            }
            sims_performed_total = sims_done;
        } catch (...) {
            if (!config_.reuse_tree) {
                reset_root();
            }
            throw;
        }
    }

    // Aggregate statistics at root via aggregate() (ZC-264 refactoring to eliminate duplicate code)
    const int num_actions = root_state.num_actions();
    result = aggregate(*root_, num_legal, num_actions);
    result.batch_size = config_.batch_size;
    result.retained_visits = retained_visits;
    // Actual simulations completed; an aborted search returns the best move
    // from the tree built so far rather than the requested budget.
    result.new_simulations = sims_performed_total;
    last_retained_visits_ = retained_visits;

    // Post-search lifecycle checks
    if (!config_.reuse_tree) {
        reset_root();
    } else {
        // Enforce hard cap: if tree grew beyond max_nodes, reset root
        if (live_node_count() > config_.max_nodes) {
            reset_root();
        }
    }

    return result;
}


std::unique_ptr<MCTS::Node> MCTS::create_unscored_node(const Game& state) {
    StateEvalInfo info = extract_state_info(state);
    auto node = std::make_unique<Node>();
    node->legal_actions = std::move(info.legal_actions);
    int k = static_cast<int>(node->legal_actions.size());

    node->priors.assign(k, k > 0 ? 1.0f / k : 0.0f);
    node->visit_counts.assign(k, 0);
    node->total_values.assign(k, 0.0f);
    node->virtual_losses.assign(k, 0);
    node->children.resize(k);

    if (info.is_terminal) {
        node->is_terminal = true;
        node->terminal_val = info.terminal_val;
        return node;
    }
    if (k == 0) {
        node->is_terminal = true;
        node->terminal_val = 0.0f;
        return node;
    }
    return node;
}

void MCTS::set_priors(Node& node, const float* policy, int policy_size, bool is_root) {
    int k = static_cast<int>(node.legal_actions.size());
    if (k == 0) return;
    node.scored = true;

    float p_sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        int a = node.legal_actions[i];
        float p = (a >= 0 && a < policy_size) ? policy[a] : 0.0f;
        node.priors[i] = p;
        p_sum += p;
    }

    if (p_sum > 1e-8f) {
        for (int i = 0; i < k; ++i) {
            node.priors[i] /= p_sum;
        }
    } else {
        for (int i = 0; i < k; ++i) {
            node.priors[i] = 1.0f / k;
        }
    }

    if (is_root && config_.add_noise && k > 0) {
        std::vector<float> noise;
        sample_dirichlet(k, config_.dirichlet_alpha, noise);
        float eps = config_.dirichlet_weight;
        for (int i = 0; i < k; ++i) {
            node.priors[i] = (1.0f - eps) * node.priors[i] + eps * noise[i];
        }
    }
}

void MCTS::backup_path(const std::vector<std::pair<Node*, int>>& path, float leaf_val) {
    float v = leaf_val;
    for (int i = static_cast<int>(path.size()) - 1; i >= 0; --i) {
        Node* node = path[i].first;
        int act_idx = path[i].second;

        node->virtual_losses[act_idx] -= config_.virtual_loss;
        v = -v; // Zero-sum value perspective alternation
        node->total_values[act_idx] += v;
        node->visit_counts[act_idx] += 1;
    }
}

std::vector<float> MCTS::cached_policy_full(const CachedEval& cached, int num_actions) const {
    if (!cached.sparse) {
        return cached.policy;
    }
    std::vector<float> full(static_cast<size_t>(num_actions > 0 ? num_actions : 0), 0.0f);
    for (size_t i = 0; i < cached.top_idx.size(); ++i) {
        const int a = cached.top_idx[i];
        if (a >= 0 && a < num_actions) {
            full[static_cast<size_t>(a)] = cached.top_prob[i];
        }
    }
    return full;
}

size_t MCTS::cache_policy_floats() const {
    size_t total = 0;
    for (const auto& entry : nn_cache_) {
        total += entry.second.sparse
                     ? (entry.second.top_prob.size() + entry.second.top_idx.size())
                     : entry.second.policy.size();
    }
    return total;
}

void MCTS::cache_insert(uint64_t h, std::vector<float> policy, float value, float moves_left) {
    CachedEval entry;
    entry.value = value;
    entry.moves_left = moves_left;
    const int topk = config_.nn_cache_topk;
    if (topk > 0 && static_cast<int>(policy.size()) > topk) {
        // Keep only the K highest-probability moves: the search only ever reads
        // the policy of legal children, and K is chosen >= the branching factor.
        entry.sparse = true;
        std::vector<int> idx(policy.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(),
                          [&policy](int a, int b) { return policy[a] > policy[b]; });
        entry.top_idx.reserve(static_cast<size_t>(topk));
        entry.top_prob.reserve(static_cast<size_t>(topk));
        for (int i = 0; i < topk; ++i) {
            entry.top_idx.push_back(static_cast<int32_t>(idx[i]));
            entry.top_prob.push_back(policy[idx[i]]);
        }
    } else {
        entry.policy = std::move(policy);
    }

    auto it = nn_cache_.find(h);
    if (it != nn_cache_.end()) {
        // Refreshing an existing key must not leave a stale duplicate in the LRU list.
        const auto lru_it = it->second.lru_it;
        it->second = std::move(entry);
        it->second.lru_it = lru_it;
        nn_cache_lru_.splice(nn_cache_lru_.begin(), nn_cache_lru_, lru_it);
        return;
    }
    const size_t cap = (config_.nn_cache_cap > 0) ? config_.nn_cache_cap : NN_CACHE_CAP;
    if (nn_cache_.size() >= cap) {
        cache_evict_lru();
    }
    nn_cache_lru_.push_front(h);
    entry.lru_it = nn_cache_lru_.begin();
    nn_cache_.emplace(h, std::move(entry));
}

void MCTS::debug_evict_all_cached_evals() {
    nn_cache_.clear();
    nn_cache_lru_.clear();
}

std::vector<float> MCTS::debug_root_priors() const {
    if (!root_) return {};
    return root_->priors;
}

void MCTS::evict_cached_key(uint64_t h) {
    auto it = nn_cache_.find(h);
    if (it == nn_cache_.end()) return;
    nn_cache_lru_.erase(it->second.lru_it);
    nn_cache_.erase(it);
}

std::vector<std::vector<float>> MCTS::debug_all_priors() const {
    std::vector<std::vector<float>> out;
    if (!root_) return out;
    std::vector<const Node*> stack{root_.get()};
    while (!stack.empty()) {
        const Node* n = stack.back();
        stack.pop_back();
        if (!n->is_terminal && n->priors.size() >= 2) out.push_back(n->priors);
        for (const auto& child : n->children) {
            if (child) stack.push_back(child.get());
        }
    }
    return out;
}

std::vector<float> MCTS::debug_child_priors(int action) const {
    if (!root_) return {};
    int idx = find_action_index(*root_, action);
    if (idx < 0 || !root_->children[idx]) return {};
    return root_->children[idx]->priors;
}

SearchResult MCTS::aggregate(const Node& root, int num_legal, int num_actions) const {
    // Canonical root-aggregation logic (ZC-264): unified implementation shared by
    // search() (serial/internal-batched paths) and search_batched() (legacy path).
    SearchResult result;
    result.action_visits.assign(num_actions, 0.0f);
    int total_visits = 0;
    int max_visits = -1;
    int best_act = -1;
    int second_visits = -1;
    int second_act = -1;
    float sum_q = 0.0f;
    result.action_values.assign(num_actions, 0.0f);

    for (int i = 0; i < num_legal; ++i) {
        int act = root.legal_actions[i];
        int n = root.visit_counts[i];
        total_visits += n;
        if (act >= 0 && act < num_actions) {
            result.action_visits[act] = static_cast<float>(n);
            if (n > 0) {
                result.action_values[act] = root.total_values[i] / static_cast<float>(n);
            }
        }
        if (n > max_visits) {
            second_visits = max_visits;
            second_act = best_act;
            max_visits = n;
            best_act = act;
        } else if (n > second_visits) {
            second_visits = n;
            second_act = act;
        }
        if (n > 0) {
            sum_q += root.total_values[i];
        }
    }

    // Audit 2026-11-28 NB-2: with zero accumulated visits (e.g. a non-positive
    // simulation budget reaching this point, or an immediate abort) the
    // max-scan above elects legal_actions[0] with an all-zero distribution —
    // a misleading non-crash result. Report the "no action" sentinel instead.
    result.best_action = (total_visits > 0) ? best_act : -1;
    result.second_best_action = (total_visits > 0 && second_visits > 0) ? second_act : -1;
    result.root_value = (total_visits > 0) ? (sum_q / static_cast<float>(total_visits)) : 0.0f;
    result.max_depth_reached = max_depth_reached_;

    if (total_visits > 0) {
        for (auto& v : result.action_visits) {
            v /= static_cast<float>(total_visits);
        }
    }
    return result;
}

SearchResult MCTS::search_batched(const Game& root_state, int num_simulations,
                                  const RawBatchEvaluator& batch_eval, int batch_size,
                                  const AbortFn& abort_fn) {
    if (is_searching_) {
        throw std::runtime_error("MCTS re-entrancy not allowed");
    }
    is_searching_ = true;
    struct Guard {
        MCTS* mcts;
        Guard(MCTS* m) : mcts(m) {}
        ~Guard() { mcts->is_searching_ = false; }
    } g(this);

    max_depth_reached_ = 0;
    const int B = batch_size > 0 ? batch_size : 1;
    const int state_size = root_state.state_size();
    const int num_actions = root_state.num_actions();

    // Root evaluation (single-element batch if not in cache)
    const uint64_t root_h = MCTS::cache_key(root_state);
    const CachedEval* root_cached = cache_lookup(root_h);
    auto root = create_unscored_node(root_state);
    int num_legal = static_cast<int>(root->legal_actions.size());
    if (num_legal == 0 || root->is_terminal) {
        SearchResult early;
        early.action_visits.assign(num_actions, 0.0f);
        early.action_values.assign(num_actions, 0.0f);
        early.root_value = root->terminal_val;
        return early;
    }

    if (root_cached != nullptr) {
        const std::vector<float> root_policy = cached_policy_full(*root_cached, num_actions);
        set_priors(*root, root_policy.data(), static_cast<int>(root_policy.size()), true);
        root->eval_val = root_cached->value;
        root->moves_left = root_cached->moves_left;
    } else {
        std::vector<float> root_planes(static_cast<size_t>(state_size));
        root_state.encode_state(root_planes.data());
        auto root_res = batch_eval(root_planes, 1);
        if (!root_res.first.empty()) {
            int have = static_cast<int>(root_res.first.size());
            set_priors(*root, root_res.first.data(), have < num_actions ? have : num_actions, true);
        }
        float root_eval = root_res.second.empty() ? 0.0f : root_res.second[0];
        root->eval_val = root_eval;
        cache_insert(root_h, std::move(root_res.first), root_eval);
    }

    struct PendingLeaf {
        Node* node = nullptr;
        std::unique_ptr<Game> state;
        uint64_t hash = 0;
        std::vector<std::vector<std::pair<Node*, int>>> paths;
        std::vector<Node*> duplicate_nodes;
    };

    int sims_done = 0;
    std::vector<float> flat;
    flat.reserve(static_cast<size_t>(B) * static_cast<size_t>(state_size));

    auto last_abort_poll = std::chrono::steady_clock::now();
    int batch_iter = 0;
    while (sims_done < num_simulations) {
        // Abort polling with wall-clock check and iteration interval (ZC-226)
        batch_iter++;
        auto now_poll = std::chrono::steady_clock::now();
        if (abort_fn && (((batch_iter % 10) == 0) ||
                         (now_poll - last_abort_poll) >= std::chrono::milliseconds(1))) {
            last_abort_poll = now_poll;
            if (abort_fn()) {
                break;
            }
        }
        std::vector<PendingLeaf> batch;
        batch.reserve(static_cast<size_t>(B));
        std::unordered_map<Node*, size_t> pending_index;
        std::unordered_map<uint64_t, size_t> hash_index;

        // Gather up to B leaves (selection with virtual loss, optimistic expansion)
        std::vector<std::vector<std::pair<Node*, int>>> collided_paths;
        int collisions = 0;
        const int max_collisions = std::max(1, B);
        while (sims_done < num_simulations && static_cast<int>(batch.size()) < B && collisions < max_collisions) {
            Node* curr_node = root.get();
            auto sim_state = root_state.clone();
            std::vector<std::pair<Node*, int>> search_path;
            float parent_q = root->eval_val;
            bool consumed = false;

            while (!curr_node->is_terminal && !curr_node->legal_actions.empty()) {
                auto pit = pending_index.find(curr_node);
                if (pit != pending_index.end()) {
                    // Selected an unscored node already pending in this batch.
                    // Keep virtual loss on this path during batch gathering so subsequent
                    // rollouts explore other branches; revert after the gathering loop.
                    collided_paths.push_back(std::move(search_path));
                    ++collisions;
                    consumed = true;
                    break;
                }

                int action_idx = select_action(*curr_node, parent_q, curr_node == root_.get());

                search_path.push_back({curr_node, action_idx});
                if (static_cast<int>(search_path.size()) > max_depth_reached_) {
                    max_depth_reached_ = static_cast<int>(search_path.size());
                }
                curr_node->virtual_losses[action_idx] += config_.virtual_loss;

                // Parent Q for next level: correctly negated for opponent perspective (DEF-01)
                int n = curr_node->visit_counts[action_idx];
                if (n > 0) {
                    parent_q = -(curr_node->total_values[action_idx] / static_cast<float>(n));
                }

                int action = curr_node->legal_actions[action_idx];
                sim_state->apply_action(action);

                if (!curr_node->children[action_idx]) {
                    curr_node->children[action_idx] = create_unscored_node(*sim_state);
                    curr_node = curr_node->children[action_idx].get();
                    break;
                }
                curr_node = curr_node->children[action_idx].get();
            }
            if (consumed) {
                continue;
            }

            if (curr_node->is_terminal) {
                backup_path(search_path, curr_node->terminal_val);
                sims_done++;
                continue;
            }

            const uint64_t h = MCTS::cache_key(*sim_state);
            if (const CachedEval* cached = cache_lookup(h)) {
                const std::vector<float> cached_policy = cached_policy_full(*cached, num_actions);
                set_priors(*curr_node, cached_policy.data(),
                           static_cast<int>(cached_policy.size()), false);
                curr_node->moves_left = cached->moves_left;
                backup_path(search_path, cached->value);
                sims_done++;
                continue;
            }

            // Deduplication by hash across distinct nodes in the same batch
            auto hit = hash_index.find(h);
            if (hit != hash_index.end()) {
                batch[hit->second].paths.push_back(std::move(search_path));
                if (curr_node != batch[hit->second].node) {
                    batch[hit->second].duplicate_nodes.push_back(curr_node);
                }
                ++batch_duplicates_;
                // Register the duplicate as pending too: without this entry a
                // later rollout in this batch descends THROUGH the unscored
                // transposition using uniform priors (ZC-054).
                pending_index[curr_node] = hit->second;
                sims_done++;
                continue;
            }

            PendingLeaf leaf;
            leaf.node = curr_node;
            leaf.state = std::move(sim_state);
            leaf.hash = h;
            leaf.paths.push_back(std::move(search_path));

            size_t idx = batch.size();
            pending_index[curr_node] = idx;
            hash_index[h] = idx;
            batch.push_back(std::move(leaf));
            sims_done++;
        }

        // Revert virtual losses from any collided rollouts before evaluation/backup.
        for (auto& path : collided_paths) {
            for (auto& step : path) {
                step.first->virtual_losses[step.second] -= config_.virtual_loss;
            }
        }
        collided_paths.clear();

        if (batch.empty()) break;

        // Dispatches single batch evaluation
        flat.clear();
        for (auto& leaf : batch) {
            size_t base = flat.size();
            flat.resize(base + static_cast<size_t>(state_size));
            leaf.state->encode_state(flat.data() + base);
        }

        auto res = batch_eval(flat, static_cast<int>(batch.size()));
        const std::vector<float>& all_policy = res.first;
        const std::vector<float>& all_values = res.second;

        for (size_t i = 0; i < batch.size(); ++i) {
            PendingLeaf& leaf = batch[i];
            float v = (i < all_values.size()) ? all_values[i] : 0.0f;
            std::vector<float> policy_row;
            size_t off = i * static_cast<size_t>(num_actions);
            if (off < all_policy.size()) {
                size_t avail = std::min(static_cast<size_t>(num_actions), all_policy.size() - off);
                policy_row.assign(all_policy.begin() + off, all_policy.begin() + off + avail);
            }
            set_priors(*leaf.node, policy_row.data(), static_cast<int>(policy_row.size()), false);
            for (Node* dup_node : leaf.duplicate_nodes) {
                if (dup_node) {
                    set_priors(*dup_node, policy_row.data(), static_cast<int>(policy_row.size()),
                               false);
                }
            }
            cache_insert(leaf.hash, std::move(policy_row), v);
            for (auto& path : leaf.paths) {
                backup_path(path, v);
            }
        }
    }

    SearchResult result = aggregate(*root, num_legal, num_actions);
    result.batch_size = B;
    result.new_simulations = sims_done;
    return result;
}


} // namespace zeropawn
