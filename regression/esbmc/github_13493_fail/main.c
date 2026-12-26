// #13493: an ite between two updated arrays keeps both operands' updates.
_Bool nondet_bool(void);
int x, y, z;
struct W
{
  int *e[4096];
};
int main(void)
{
  struct W a, b;
  a.e[0] = &x;
  a.e[1] = &y;
  a.e[0] = &z;
  b.e[1] = &y;
  _Bool c = nondet_bool();
  struct W w = c ? b : a;
  __ESBMC_assert(c || w.e[0] == &x, "w.e[0] is &x");
  return 0;
}
