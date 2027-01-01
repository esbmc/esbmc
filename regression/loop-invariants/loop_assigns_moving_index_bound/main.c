/* Only the loop condition and the invariant together keep the named elements
 * below `n`. The clause names two elements, one of them fixed. */
int nondet_int();
int global[8];

int main()
{
  int i = 0, n = nondet_int();
  __ESBMC_assume(n >= 1 && n <= 5);
  global[n + 1] = 42;

  __ESBMC_loop_assigns(i, global[i + 1], global[0]);
  __ESBMC_loop_invariant(i >= 0 && i <= n);
  while (i < n)
  {
    global[i + 1] = i;
    global[0] = i;
    i++;
  }

  __ESBMC_assert(global[n + 1] == 42, "the loop ends before this element");
  return 0;
}
