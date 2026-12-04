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
};

struct SearchResult {
    int best_action = -1;
    std::vector<float> action_visits; // full policy distribution (size = game.num_actions())
    float root_value = 0.0f;
    int retained_visits = 0;
    int new_simulations = 0;
    int batch_size = 1;
};

// Evaluator function: returns (policy_distribution, scalar_value in [-1, 1])
using Evaluator = std::function<std::pair<std::vector<float>, float>(const Game&)>;

// Batch evaluator function: returns vector of (policy_distribution, scalar_value) for a batch of games
using BatchEvaluator = std::function<std::vector<std::pair<std::vector<float>, float>>(const std::vector<const Game*>&)>;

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
    // NOT required to agree move-for-move or node-for-node (ZC-199). The batched
    // path applies virtual losses to pending leaves and deduplicates
    // transpositions inside a batch, so at equal simulation budget it explores a
    // different (equal or larger) set of nodes and yields a different visit
    // distribution. Both budgets are exact and both distributions are valid
    // policy targets; code must not treat the difference as a bug or compare the
    // two paths by node count.
    SearchResult search(
        const Game& root_state,
        int num_simulations,
        const Evaluator& evaluator,
        const BatchEvaluator& batch_evaluator = nullptr,
        const AbortFn& abort_fn = nullptr
    );
    SearchResult search_batched(
        const Game& root_state,
        int num_simulations,
        const RawBatchEvaluator& batch_eval,
        int batch_size,
        const AbortFn& abort_fn = nullptr
    );
    size_t cache_size() const { return nn_cache_.size(); }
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

        static inline std::atomic<int64_t> alloc_count{0};
        static inline std::atomic<int64_t> free_count{0};

        Node();
        ~Node();
    };

    struct CachedEval {
        std::vector<float> policy;
        float value;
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
    std::unique_ptr<Node> create_node_from_info(const Game& state, StateEvalInfo&& info, bool is_root, const std::vector<float>& full_policy, float eval_val);
    std::unique_ptr<Node> create_unscored_node(const Game& state);
    void set_priors(Node& node, const float* policy, int policy_size, int num_actions, bool is_root);
    void backup_path(const std::vector<std::pair<Node*, int>>& path, float leaf_val);
    void cache_insert(uint64_t h, std::vector<float> policy, float value);
    // Look up h, marking it most-recently-used. Returns nullptr on a miss.
    const CachedEval* cache_lookup(uint64_t h);
    void cache_evict_lru();
    SearchResult aggregate(const Node& root, int num_legal, int num_actions) const;
    void sample_dirichlet(int k, float alpha, std::vector<float>& out_noise);
    int select_action(const Node& node, float parent_q) const;
    static int find_action_index(const Node& node, int action);
    bool promote_and_reroot(std::unique_ptr<Node>& target_slot, const Game& new_state);
};

} // namespace zeropawn
