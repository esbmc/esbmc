/* The havoc through a void * variable leaves x free for the ensures to fix,
 * so the path survives, and leaves y, which v does not reach, alone (#7067). */
void wipe(void *p)
{
  __ESBMC_assigns(p);
  __ESBMC_ensures(*(int *)p == 0);

  *(int *)p = 0;
}

int main(void)
{
  int x = 7;
  int y = 3;
  void *v = &x;
  wipe(v);
  __ESBMC_assert(x == 0, "the ensures fixes x after the havoc");
  __ESBMC_assert(y == 3, "y is not in the frame");
  return 0;
}
