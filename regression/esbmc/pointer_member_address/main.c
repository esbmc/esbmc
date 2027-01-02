/* Passing side of pointer_member_address_fail. */
struct s
{
  int a;
  int b;
  int row[3];
};
int main(void)
{
  struct s x;
  int *p, *q;
  __ESBMC_assume(p == &x.b && q == &x.row[1]);
  __ESBMC_assert(q - p == 2 && p != &x.a, "members");
  return 0;
}
