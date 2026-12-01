// Symex runs its scanf model whatever the program's body, so the call writes
// x and must stay.
int scanf(const char *fmt, ...)
{
  return 1;
}
int main(void)
{
  int x = 0;
  scanf("%d", &x);
  __ESBMC_assert(x == 0, "x");
  return 0;
}
