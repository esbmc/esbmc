struct S
{
  char a;
  int b;
  int c;
};

struct T
{
  int x[2];
};

int main(void)
{
  struct S s = {1, 2, 3};
  struct T t = *(struct T *)((char *)&s + 1);
  return t.x[0] == 99;
}
