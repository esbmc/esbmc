/* #11938: f writes the object g points at and leaves g alone */
int x, y;
int *g = &x;
void f(void)
{
  __ESBMC_assigns(*g);
  *g = 1;
}
int main(void)
{
  f();
  return 0;
}
