union u
{
  char *p;
  long x;
};
char a[6];

// The step makes v.p from the havoced bytes of v, and its formula does not name
// a. To assume that v.p is valid would leave the step without an execution.
int main(void)
{
  union u v;
  v.p = a;
  for (int i = 0; i < 9; i++)
  {
    char c = *v.p;
    v.p++;
  }
  return 0;
}
