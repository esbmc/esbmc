// Issue #12702: the same for an unbraced else body.
int main(void)
{
  int *p = 0;
  int c = 0;
  if (c)
    p = 0;
  else
    p = &(int){7};
  return *p;
}
