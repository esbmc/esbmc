// Under --field-sensitive-ssa symex pins the split field v.p to &a.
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
  __ESBMC_assert(a == 7, "a unchanged");
  return 0;
}
