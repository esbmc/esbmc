/* esbmc/esbmc#14638: the inductive step at k = 2 proved the second assertion
   only by assuming the first, which is violated, and no later base case checked
   it again. */
int main(void)
{
  int i = 0;
  while (i < 3)
  {
    __ESBMC_assert(i != 2, "i is not 2");
    i++;
  }
  __ESBMC_assert(i < 3, "i is below 3");
  return 0;
}
