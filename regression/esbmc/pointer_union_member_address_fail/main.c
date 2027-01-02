/* The members of a union all start at its first byte. */
struct pair
{
  int a;
  int b;
};
union u
{
  int small;
  struct pair both;
};
int main(void)
{
  union u x;
  int *p;
  __ESBMC_assert(p != &x.both.b, "member");
  return 0;
}
