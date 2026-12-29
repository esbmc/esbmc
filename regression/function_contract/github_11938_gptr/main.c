/* #11938: the clause names the pointer-typed global, by name and through a
 * pointer to it */
int x, h;
int *g = &x;
int *k = &x;
void f(int **pp)
{
  __ESBMC_requires(pp == &k);
  __ESBMC_assigns(h, g, *pp);
  h = 1;
  g = 0;
  *pp = 0;
}
int main(void)
{
  f(&k);
  return 0;
}
