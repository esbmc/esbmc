// Issue #12702: the same for an unbraced while body.
int main(void)
{
  int *p = 0;
  int i = 0;
  while (i < 2)
    p = &(int){i++};
  return *p;
}
