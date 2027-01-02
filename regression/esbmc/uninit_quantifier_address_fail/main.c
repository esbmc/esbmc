int main(void)
{
  int i;
  int x;
  _Bool r = __ESBMC_forall(&i, i != 1 || &x != 0);
  return x;
}
