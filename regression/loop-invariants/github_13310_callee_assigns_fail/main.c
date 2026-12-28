/* GitHub #13310: a callee reassigns the pointer, so the loop is left to the
 * unwinder. */
int a, b;
int *g = &a;
void setg(void)
{
  g = &b;
}
int main()
{
  int i = 0;
  __ESBMC_loop_invariant(0 <= i && i <= 3);
  while (i < 3)
  {
    setg();
    *g = 5;
    i++;
  }
  __ESBMC_assert(b == 0, "b untouched");
}
