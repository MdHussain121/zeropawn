#pragma once

#include <vector>
#include <string>
#include <list>
#include <memory>
#include <unordered_map>
#include <functional>
#include <random>
#include <utility>
#include <atomic>
#include <cstdint>
#include "zeropawn/game.hpp"

namespace zeropawn {

struct MCTSConfig {
    float c_puct = 2.0f;
    // Adaptive PUCT exploration schedule (lc0's cpuct_base / cpuct_factor form):
    //     c(N) = c_puct + cpuct_factor * ln((N + cpuct_base) / cpuct_base)
    // Opt-in: adaptive_cpuct = false keeps the historical flat c_puct exactly.
    // Published lc0 defaults are 38739 / 3.894; the schedule SHAPE is portable,
    // but the constants must be re-tuned for this engine's U-term and prior
    // calibration (see adoption.md ADP-11).
    bool adaptive_cpuct = false;
    float cpuct_base = 38739.0f;
    float cpuct_factor = 3.894f;
    // Root-specific PUCT (lc0 CPuctAtRoot / RootHasOwnCpuctParams): the root
    // uses cpuct_root instead of the schedule when root_own_cpuct is true.
    bool root_own_cpuct = false;
    float cpuct_root = 1.745f;
    // FPU strategy (lc0 fpu-strategy):
    //   0 = reduction (parent_q - fpu_reduction; the historical behaviour)
    //   1 = absolute  (fpu_value)
    //   2 = relative  (parent_q - fpu_value * |parent_q|)
    int fpu_strategy = 0;
    float fpu_value = 0.330f;
    float dirichlet_alpha = 0.3f;
    float dirichlet_weight = 0.25f;
    float fpu_reduction = 0.2f;
    int virtual_loss = 1;
    bool add_noise = false;
    uint64_t seed = 42;
    bool reuse_tree = false;
    size_t max_nodes = 25000;
    int batch_size = 1;
    // Per-instance cap on NN-evaluation cache entries. Defaults to NN_CACHE_CAP;
    // play workloads (UCI/match) can lower it to bound memory in long sessions
    // (a full 4,672-float policy is ~18.7 KB per entry).
    size_t nn_cache_cap = 0;  // 0 = use NN_CACHE_CAP
    // Adoption ADP-12 (MLH selection term). 0 = off, which keeps selection
    // bit-identical to the historical behaviour. When > 0, a child whose own
    // evaluation predicted `m` moves left gets
    //     Q_eff = Q + mlh_weight * m / (1 + N)
    // i.e. a bounded bonus for positions the net believes are further from the
    // end of the game (fewer pieces / less advanced). `m` is the moves-left
    // head output, which is trained on log1p(plies left) (see moves_left_loss),
    // it is used as-is — it is already log-scaled. The term decays with visits
    // so it cannot override Q once a child has been explored; opt-in heuristic,
    // not a claim of lc0 parity.
    float mlh_weight = 0.0f;
    // Adoption ADP-16 (sparse NN cache). 0 = store the full policy vector
    // (~18.7 KB/entry). K > 0 stores only the K highest-probability moves
    // (K * 8 B/entry) and rebuilds a zero-padded vector on lookup. Results are
    // identical unless K is smaller than the number of moves the search needs
    // to consider, so this is a memory/speed knob, not an approximation knob.
    int nn_cache_topk = 0;
};

struct SearchResult {
    int best_action = -1;
    // Second-most-visited root action (the UCI ponder move). -1 when fewer
    // than two root actions were visited.
    int second_best_action = -1;
    std::vector<float> action_visits; // full policy distribution (size = game.num_actions())
    // Mean action value Q per action index (size = game.num_actions()); 0 for
    // unvisited actions. Lets the UCI layer report per-move scores (MultiPV
    // and score wdl) without a second search.
    std::vector<float> action_values;
    float root_value = 0.0f;
    int retained_visits = 0;
    int new_simulations = 0;
    int batch_size = 1;
    // Deepest ply the selection phase reached in this search (0 = root only).
    // This is a real tree depth, unlike an iteration index; `go depth N` uses it.
    int max_depth_reached = 0;
};

// Evaluator function: returns (policy_distribution, scalar_value in [-1, 1])
// One neural evaluation. Adoption ADP-12: the moves-left (MLH) prediction travels
// with policy/value so selection can use it. A negative value means "unknown"
// (the evaluator did not supply one), and mlh_weight == 0 ignores it entirely.
struct EvalOut {
    std::vector<float> policy;
    float value = 0.0f;
    float moves_left = -1.0f;
};

using Evaluator = std::function<EvalOut(const Game&)>;

// Batch evaluator function: returns one EvalOut per game in the batch.
using BatchEvaluator = std::function<std::vector<EvalOut>(const std::vector<const Game*>&)>;

// Legacy row-major batch evaluator for search_batched backward compatibility:
using RawBatchEvaluator =
    std::function<std::pair<std::vector<float>, std::vector<float>>(const std::vector<float>&, int)>;

// Abort predicate: polled periodically during search (approximately every 32
// simulations in the serial path, once per batch in the batched paths). Return
// true to stop the search early; the tree built so far is aggregated and
// returned, so partial results are always valid best-effort results.
using AbortFn = std::function<bool()>;

class MCTS {
public:
    // Upper bound on cached NN evaluations. When the cache reaches this size, the
    // least-recently-used entry is evicted (true LRU, see cache_lookup/cache_insert).
    // Keeps memory bounded during long self-play sessions without discarding entries
    // that are still being hit every simulation.
    static constexpr size_t NN_CACHE_CAP = 100000;

    explicit MCTS(const MCTSConfig& config = MCTSConfig{});
    ~MCTS();

    // Clear the NN evaluation cache and reset retained tree.
    void clear();
    void set_seed(uint64_t seed);
    // Serial (batch_size == 1) and internal-batched (batch_size > 1) search are
    // NOT required to agree move-for-move or node-for-node (ZC-199). The
    // internal-batched path applies virtual losses to pending leaves and
    // deduplicates identical (parent, action_idx) expansions inside a batch
    // (while `search_batched` also deduplicates transpositions by hash), so at
    // equal simulation budget it explores a different (equal or larger) set of
    // nodes and yields a different visit distribution. Both budgets are exact
    // and both distributions are valid policy targets; code must not treat the
    // difference as a bug or compare the two paths by node count.
    // `root_moves`, when non-empty, restricts the root's move set to those
    // action indices (UCI `go searchmoves`). The set is intersected with the
    // position's legal moves; a filter that matches nothing throws. A
    // restricted search never reuses a retained tree (the child set differs).
    //
    // `max_tree_depth`, when > 0, caps how deep selection may descend (UCI
    // `go depth`). It bounds tree growth, not visit count: a shallow cap stops
    // the search early rather than redirecting visits to shallower nodes.
    SearchResult search(
        const Game& root_state,
        int num_simulations,
        const Evaluator& evaluator,
        const BatchEvaluator& batch_evaluator = nullptr,
        const AbortFn& abort_fn = nullptr,
        const std::vector<int>& root_moves = {},
        int max_tree_depth = 0
    );
    SearchResult search_batched(
        const Game& root_state,
        int num_simulations,
        const RawBatchEvaluator& batch_eval,
        int batch_size,
        const AbortFn& abort_fn = nullptr
    );
    size_t cache_size() const { return nn_cache_.size(); }
    // Adoption ADP-16 telemetry: total floats stored across cached evaluations.
    // Public so tests can prove the sparse representation is actually smaller.
    size_t cache_policy_floats() const;
    const MCTSConfig& get_config() const { return config_; }

    // NN-cache key: position hash mixed with the game's draw-relevant history
    // (halfmove clock, repetition flag). Two transpositions with different
    // draw status therefore never share an evaluation (SR-02).
    static uint64_t cache_key(const Game& state) {
        uint64_t h = state.get_hash();
        h ^= state.draw_history_key() * 0xBF58476D1CE4E5B9ULL + 0x9E3779B97F4A7C15ULL;
        return h;
    }

    // Subtree reuse API
    bool advance_root(int my_action, int opp_action, const Game& new_state);
    bool advance_root(int action, const Game& new_state);
    void reset_root();
    size_t live_node_count() const;
    bool has_retained_root() const { return root_ != nullptr; }
    int retained_visits() const { return last_retained_visits_; }
    // Deepest ply reached by the most recent search() (0 = root only).
    int max_depth_reached() const { return max_depth_reached_; }

    // Node allocation instrumentation (memory safety diagnostics)
    static int64_t total_allocated_nodes();
    static int64_t total_freed_nodes();
    static void reset_node_alloc_stats();
    int total_active_virtual_losses() const;

    // Diagnostics used by the native tests.
    // Priors of the retained root's child for `action`; empty when the child is
    // not expanded (or no root is retained).
    std::vector<float> debug_child_priors(int action) const;
    // Priors of the retained root itself; empty when no root is retained.
    std::vector<float> debug_root_priors() const;
    // Priors of every non-terminal retained node with >= 2 legal actions.
    std::vector<std::vector<float>> debug_all_priors() const;
    // Number of rollouts in search_batched() that descended through a node whose
    // NN evaluation was still pending in the current batch. Must stay 0: such a
    // node has only uniform placeholder priors, so descending through it wastes
    // simulations and builds a tree from unscored policy (ZC-054).
    int debug_unscored_descents() const { return unscored_descents_; }
    // Number of candidates that hit the NN cache during gather (ZC-053 path).
    int debug_gather_cache_hits() const { return gather_cache_hits_; }
    // Number of intra-batch transpositions deduplicated (ZC-054 path).
    int debug_batch_duplicates() const { return batch_duplicates_; }
    // Gather-time cache hits whose entry was evicted again before the child was
    // constructed -- the exact window ZC-053 fixes.
    int debug_gather_hits_evicted() const { return gather_hits_evicted_; }
    // Drop every cached evaluation (diagnostic).
    void debug_evict_all_cached_evals();
    // When enabled, every cache hit gathered in a batch has its entry dropped
    // after the gather and before any child is constructed -- the exact window
    // ZC-053 is about. A state that hit the cache during a gather cannot also be
    // a leaf of that gather (later candidates reaching it hit as well), so the
    // batch's own inserts cannot re-populate the dropped key: the window is
    // exercised deterministically instead of left to LRU luck.
    void debug_set_evict_gathered_hits(bool enabled) { debug_evict_gathered_hits_ = enabled; }

private:
    struct Node {
        uint64_t state_hash = 0;
        std::vector<int> legal_actions;
        std::vector<float> priors;
        std::vector<int> visit_counts;
        std::vector<float> total_values;
        std::vector<int> virtual_losses;
        std::vector<std::unique_ptr<Node>> children;
        bool is_terminal = false;
        float terminal_val = 0.0f;
        float eval_val = 0.0f;
        // False until an NN evaluation has supplied this node's policy/value.
        bool scored = false;
        // Adoption ADP-12: moves left predicted for THIS node's position.
        // < 0 means unknown (no MLH term is applied for this child).
        float moves_left = -1.0f;

        static inline std::atomic<int64_t> alloc_count{0};
        static inline std::atomic<int64_t> free_count{0};

        Node();
        ~Node();
    };

    struct CachedEval {
        // Full policy vector. EMPTY when `sparse` is true (ADP-16).
        std::vector<float> policy;
        // Sparse representation: top-K (action, probability) pairs.
        std::vector<int32_t> top_idx;
        std::vector<float> top_prob;
        bool sparse = false;
        float value = 0.0f;
        float moves_left = -1.0f;
        // Position of this key in nn_cache_lru_ (front = most recently used).
        std::list<uint64_t>::iterator lru_it;
    };

    MCTSConfig config_;
    std::mt19937_64 rng_;
    std::unordered_map<uint64_t, CachedEval> nn_cache_;
    // Recency order for nn_cache_: front is the most recently used key.
    std::list<uint64_t> nn_cache_lru_;

    std::unique_ptr<Node> root_;
    int last_retained_visits_ = 0;
    int max_depth_reached_ = 0;
    bool is_searching_ = false;
    // Count of rollouts that descended through an unscored pending node (ZC-054).
    int unscored_descents_ = 0;
    int gather_cache_hits_ = 0;
    int batch_duplicates_ = 0;
    int gather_hits_evicted_ = 0;
    bool debug_evict_gathered_hits_ = false;

    // Remove one cached evaluation and its LRU list node.
    void evict_cached_key(uint64_t h);

    static void safe_delete_tree(std::unique_ptr<Node>& root);
    static size_t count_nodes(const Node* node);

    struct StateEvalInfo {
        bool is_terminal = false;
        float terminal_val = 0.0f;
        std::vector<int> legal_actions;
    };
    static StateEvalInfo extract_state_info(const Game& state);

    std::unique_ptr<Node> create_node(const Game& state, bool is_root, const Evaluator& evaluator);
    std::unique_ptr<Node> create_node_from_info(const Game& state, StateEvalInfo&& info, bool is_root, const std::vector<float>& full_policy, float eval_val, float moves_left = -1.0f);
    std::unique_ptr<Node> create_unscored_node(const Game& state);
    void set_priors(Node& node, const float* policy, int policy_size, bool is_root);
    // Restrict the retained root's children to `allowed` (action indices),
    // preserving index alignment of every per-action vector and renormalising
    // the kept priors. Throws when the intersection is empty.
    void filter_root_moves(const std::vector<int>& allowed);
    void backup_path(const std::vector<std::pair<Node*, int>>& path, float leaf_val);
    void cache_insert(uint64_t h, std::vector<float> policy, float value, float moves_left = -1.0f);
    // Look up h, marking it most-recently-used. Returns nullptr on a miss.
    const CachedEval* cache_lookup(uint64_t h);
    // Rebuild a full-length policy from a (possibly sparse) cached evaluation.
    std::vector<float> cached_policy_full(const CachedEval& cached, int num_actions) const;
    void cache_evict_lru();
    SearchResult aggregate(const Node& root, int num_legal, int num_actions) const;
    void sample_dirichlet(int k, float alpha, std::vector<float>& out_noise);
    int select_action(const Node& node, float parent_q, bool is_root) const;
    static int find_action_index(const Node& node, int action);
    bool promote_and_reroot(std::unique_ptr<Node>& target_slot, const Game& new_state);
};

} // namespace zeropawn
