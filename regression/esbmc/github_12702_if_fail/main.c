// Issue #12702: the literal's lifetime ends with the unbraced if body.
int main(void)
{
  int *p = 0;
  int c = 1;
  if (c)
    p = &(int){7};
  return *p;
}
