/* GitHub #13877: the callee changes its parameter through a cast of its
 * address. */
int g;
void a(int *p)
{
  *(int **)&p = &g;
  *p = 7;
}
int main(void)
{
  int c = 0, i = 0;
  __ESBMC_loop_invariant(0 <= i && i <= 3);
  while (i < 3)
  {
    a(&c);
    i++;
  }
  __ESBMC_assert(g == 0, "g untouched");
}
