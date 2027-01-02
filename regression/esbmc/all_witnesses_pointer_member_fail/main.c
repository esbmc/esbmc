/* A pointer in a struct, to two members and into the middle of a third. */
struct s
{
  int k;
  char *p;
};
struct t
{
  int a;
  int b;
  int c;
};
int main(void)
{
  struct t x;
  struct s v;
  __ESBMC_assume(v.k == 7);
  char *c = (char *)&x.c;
  __ESBMC_assert(
    v.p != (char *)&x.a && v.p != (char *)&x.b && v.p != c + 2, "pointer");
  return 0;
}
