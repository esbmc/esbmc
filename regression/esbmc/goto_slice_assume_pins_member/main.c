struct s
{
  int *p;
};
int a = 7;
int *nondet_ptr(void);
int main(void)
{
  struct s v;
  v.p = nondet_ptr();
  __ESBMC_assume(v.p == &a);
  *v.p = 5;
  __ESBMC_assert(a == 5, "a written");
  return 0;
}
