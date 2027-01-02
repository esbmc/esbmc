struct
{
  char *p;
} v[2];
char a[6] = {1, 1, 1, 1, 1, 1};

// A pointer in an array element has no target after the havoc either.
int main(void)
{
  v[1].p = a;
  for (int i = 0; i < 9; i++)
  {
    char c = *v[1].p;
    v[1].p++;
  }
  return 0;
}
