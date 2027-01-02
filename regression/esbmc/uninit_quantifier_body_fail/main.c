int main(void)
{
  int i = 5;
  int x;
  _Bool r = __ESBMC_forall(&i, !(i >= 0 && i < 2) || x == 1);
  return r;
}
