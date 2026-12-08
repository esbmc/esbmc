// Not a transition system (p is a pointer in the loop state); a[0] reaches 2.
int main()
{
  int a[2] = {0, 0};
  int *p = a;
  unsigned char x = 0;
  for (;;)
  {
    __ESBMC_assert(a[0] < 2, "a bounded");
    *p = x;
    p = (p == a) ? a + 1 : a;
    x = (x + 1) & 3;
  }
}
