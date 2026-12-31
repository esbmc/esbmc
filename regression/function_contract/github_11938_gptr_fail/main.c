/* #11938: a write to a pointer-typed global is outside the clause */
int x, h;
int *g = &x;
void f(void)
{
  __ESBMC_assigns(h);
  h = 1;
  g = 0;
}
int main(void)
{
  f();
  return 0;
}
