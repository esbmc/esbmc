/* The invariant is the outer loop's. The inner loop has none. */
int main(void)
{
  unsigned i = 0, x = 0;
  __ESBMC_loop_invariant(i <= 5 && x == 2 * i);
  while (i < 5)
  {
    for (int j = 0; j < 2; j++)
      x++;
    i++;
  }
  __ESBMC_assert(x == 11, "end");
}
