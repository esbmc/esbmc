/* The invariant is the first loop's. The second loop has none. */
int main(void)
{
  unsigned i = 0, x = 0;
  __ESBMC_loop_invariant(i <= 5 && x == 0);
  while (i < 5)
    i++;
  while (x < 3)
    x++;
  __ESBMC_assert(x == 4, "end");
}
