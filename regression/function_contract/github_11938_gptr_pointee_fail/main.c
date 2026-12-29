/* #11938: naming *g lets f write the object g points at, not g */
int x, y;
int *g = &x;
void f(void)
{
  __ESBMC_assigns(*g);
  *g = 1;
  g = &y;
}
int main(void)
{
  f();
  return 0;
}
