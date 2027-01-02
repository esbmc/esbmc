/* The counterexample has to name the members the pointers hold. */
struct s
{
  int a;
  int b;
  int row[3];
  struct
  {
    char c;
    int d;
  } in;
};
int main(void)
{
  struct s x;
  int *p, *q, *r;
  __ESBMC_assert(p != &x.b || q != &x.row[1] || r != &x.in.d, "members");
  return 0;
}
