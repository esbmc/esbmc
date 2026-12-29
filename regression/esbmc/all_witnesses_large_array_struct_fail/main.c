struct s
{
  int c;
  int a[1UL << 30];
};
int main(void)
{
  struct s v, w;
  w = v;
  __ESBMC_assert(
    w.a[1UL << 29] < 5 || w.a[1UL << 29] > 6 || w.c != 1, "copied member");
  return 0;
}
