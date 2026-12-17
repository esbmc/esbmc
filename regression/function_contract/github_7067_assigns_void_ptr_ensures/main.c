/* The havoc through a void * parameter leaves the ensures to decide x, and
 * an object the call was not given keeps its value (#7067). */
void wipe(void *p)
{
  __ESBMC_assigns(p);
  __ESBMC_ensures(*(int *)p == 0);

  *(int *)p = 0;
}

int main(void)
{
  int x = 7, y = 5;
  wipe(&x);
  __ESBMC_assert(x == 0, "the ensures sets x");
  __ESBMC_assert(y == 5, "y is not in the frame");
  return 0;
}
