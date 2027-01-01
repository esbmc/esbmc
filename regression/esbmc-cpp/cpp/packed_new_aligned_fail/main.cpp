struct __attribute__((packed)) S
{
  int i;
  char c[21];
};
union __attribute__((packed)) U
{
  int i;
  char c[21];
};

int main()
{
  S *s = new S[2];
  U *u = new U[2];
  int *p = &s->i, *q = &u->i;
  *p = 1;
  *q = 2;
  q = &u[1].i;
  *q = 3;
}
