int b;
int *p;

void setp(void)
{
  p = &b;
  b = 5;
}

int main(void)
{
  int a = 1;
  p = &a;
  while (*p > 0)
  {
    *p = *p - 1;
    setp();
  }
  return 0;
}
