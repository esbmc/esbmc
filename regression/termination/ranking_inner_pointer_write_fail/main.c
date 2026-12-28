// The inner loop adds 2 to *p, so the outer one adds 1.
int main(void)
{
  int a = 5, i;
  int *p = &a;
  while (*p > 0)
  {
    i = 0;
    while (i < 2)
    {
      *p = *p + 1;
      i = i + 1;
    }
    *p = *p - 1;
  }
  return 0;
}
