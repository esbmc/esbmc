/* The clause names the element at the value `i` has when an iteration starts,
 * so the loop never names global[7]. */
int global[8];

int main()
{
  int i = 0;
  global[7] = 42;

  __ESBMC_loop_assigns(i, global[i]);
  __ESBMC_loop_invariant(i >= 0 && i <= 7);
  while (i < 7)
  {
    global[i] = i;
    i++;
  }

  __ESBMC_assert(global[7] == 42, "element outside the loop's writes is held");
  return 0;
}
