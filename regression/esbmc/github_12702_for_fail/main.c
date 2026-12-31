// Issue #12702: the same for an unbraced for body.
int main(void)
{
  int *p = 0;
  for (int i = 0; i < 2; i++)
    p = &(int){i};
  return *p;
}
