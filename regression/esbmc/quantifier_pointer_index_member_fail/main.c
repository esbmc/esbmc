struct s
{
  int v;
};

int main(void)
{
  struct s x = {1}, y = {0};
  struct s *a[2] = {&x, &y};
  struct s **p = a;
  int i = 0;
  __ESBMC_assert(
    __ESBMC_forall(&i, !(i >= 0 && i < 2) || p[i]->v == 1), "y.v is 0");
  return 0;
}
