struct s
{
  int c;
  char a[1UL << 40];
};
struct s v;
int main(void)
{
  struct s w;
  w.a[1UL << 39] = 1;
  v = w;
  __ESBMC_assert(v.a[1UL << 39] == 2, "middle");
  return 0;
}
