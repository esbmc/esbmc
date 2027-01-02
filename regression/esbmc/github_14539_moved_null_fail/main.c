int main(void)
{
  int *p = 0;
  p = (int *)((unsigned long)p + 4);
  return *p;
}
