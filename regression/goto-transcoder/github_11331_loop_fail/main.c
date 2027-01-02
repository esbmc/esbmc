int main()
{
  unsigned x = 1;
  int n = 0;
  while (__builtin_ctz(x) == 0 && n < 2)
  {
    x = x - 1;
    n = n + 1;
  }
  return n;
}
