/* GitHub #13877: the copy may point to a global, so the loop is left to the
 * unwinder. */
int g;
void a(int *p)
{
  int *q = p;
  if (*p == 7)
    q = &g;
  *q = 7;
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
