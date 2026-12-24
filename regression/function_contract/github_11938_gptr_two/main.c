/* #11938: g is the only global, so set has none left to compare; it must not
 * be held to the snapshot taken for get */
int *g;
int *get(void)
{
  __ESBMC_assigns();
  return g;
}
void set(int *p)
{
  __ESBMC_assigns(g);
  g = p;
}
int main(void)
{
  int x;
  get();
  set(&x);
  return 0;
}
