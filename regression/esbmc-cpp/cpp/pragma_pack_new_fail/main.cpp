#pragma pack(push, 2)
struct S
{
  int i;
  char c[17];
};
union U
{
  int i;
  char c[17];
};
#pragma pack(pop)

int main()
{
  S *s = new S[2];
  U *u = new U[2];
  int *p = &s->i, *q = &u->i;
  *p = 1;
  *q = 2;
  q = &u[1].i; // at offset 18
  *q = 3;
}
