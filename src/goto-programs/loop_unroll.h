#ifndef ESBMC_GOTO_ALGORITHMS_H
#define ESBMC_GOTO_ALGORITHMS_H

#include <goto-programs/goto_functions_algorithm.h>
#include <util/message/message.h>
#include <unordered_map>
#include <unordered_set>

/**
 * @brief This is the base class that unroll
 * a loop (in an unsound way), the idea is to
 * copy-paste the contents of the loop N times
 * and ignore its conditions.
 *
 * If you need a sound approach for this unrolling
 * you can try commit: d4a196881af560568960d8eb48b5b22ef4bddf5e
 *
 */
class unsound_loop_unroller : public goto_functions_algorithm
{
public:
  unsound_loop_unroller() : goto_functions_algorithm(true)
  {
  }

protected:
  bool runOnLoop(loopst &loop, goto_programt &goto_program) override;

  /**
   * @brief Get the number of iteractions to unroll the loop
   *
   * @param loop
   * @return int negative means error, positive is the quantity to unroll
   */
  virtual int
  get_loop_bounds(loopst &loop, const goto_programt &goto_program) = 0;
};

/**
 * @brief This goes through every loop of the program and tries to
 * check if it is a bounded loop, if it is, it will be unrolled all
 * times needed. The intention is to simplify structures such as:
 *
 * SYMBOL = K0
 * 1: IF !(SYMBOL < K) THEN GOTO 2
 *    P
 *    SYMBOL = SYMBOL + 1
 *    GOTO 1
 * 2: Q
 *
 * If K > K0 and P does not contain assignments over SYMBOL, then this
 * is converted into:
 *
 * P
 * SYMBOL = SYMBOL + 1
 * ...  // K - K0 times
 * P
 * SYMBOL = SYMBOL + 1
 * Q
 */
class bounded_loop_unroller : public unsound_loop_unroller
{
public:
  /**
   * Note: the default value for unroll_limit is based on testing
   */
  explicit bounded_loop_unroller(size_t unroll_limit = 1000)
    : unsound_loop_unroller(), unroll_limit(unroll_limit)
  {
  }

  /**
   * @brief Get the number of bounded loops that were detected
   *        after the algorithm has run
   *
   * @return number of bounded loops
   */
  unsigned get_number_of_bounded_loops()
  {
    return number_of_bounded_loops;
  }

protected:
  // Sets an upper limit for the quantity of loops
  const size_t unroll_limit;
  int get_loop_bounds(loopst &loop, const goto_programt &goto_program) override;
  bool runOnProgram(goto_functionst &goto_functions) override;

private:
  unsigned number_of_bounded_loops = 0;

  /// The parameters that hold the same constant on every run of their function
  /// (#13295).
  std::unordered_map<irep_idt, BigInt, irep_id_hash> constant_params;
};

/**
 * @brief This transformation detects whether the unroll intrinsic was
 * used and then mark the loop with the specific unwind
 *
 * __ESBMC_unroll(4);
 * for(int i = 0; i < 4; i++)
 *
 * vvvvv
 *
 * FUNCTION_CALL __ESBMC_unroll(N)
 * DECL i
 * i = 0
 * 1: ...
 *
 * We want to automatically set the next loop unwinding to 4.
 *
 * The intrinsic is bound to the loop whose head immediately follows it,
 * skipping over the loop preamble (variable declarations, initialisers and
 * condition side-effects such as `while (int v = f())`). Any __ESBMC_unroll
 * call that is not directly followed by a loop is reported as misplaced.
 */
class apply_intrinsic_unroller : public goto_functions_algorithm
{
public:
  apply_intrinsic_unroller() : goto_functions_algorithm(true)
  {
  }

  bool run(goto_functionst &goto_functions) override;

protected:
  bool runOnLoop(loopst &loop, goto_programt &goto_program) override;

private:
  /// Bind the __ESBMC_unroll call at `call` to `loop` and record it as
  /// matched. Returns true on success.
  bool apply_unroll(goto_programt::targett call, loopst &loop);

  /// __ESBMC_unroll calls that were successfully bound to a loop. Used after
  /// the loop walk to warn about the ones that were left unmatched.
  std::unordered_set<const goto_programt::instructiont *> matched_calls;
};

#endif
