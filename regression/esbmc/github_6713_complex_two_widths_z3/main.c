/* Z3 names a datatype by its tag: the two complex types need distinct ones. */
#include <assert.h>
#include <stdlib.h>
unsigned nondet_uint(void);
struct x
{
  char c;
  _Complex float f;
};
int main(void)
{
  unsigned i = nondet_uint() % 3;

  /* a complex array object, through an element pointer */
  _Complex double z[3] = {0};
  _Complex double *p = &z[i];
  *p = 3.0 + 4.0i;
  assert(__real__ z[i] == 3 && __imag__ z[i] == 4);
  assert(__imag__ z[(i + 1) % 3] == 0);
  assert(((double *)z)[2 * i + 1] == 4);

  /* a complex member of an array element */
  struct x a[3] = {0};
  struct x *q = &a[i];
  q->f = 1.0f + 2.0fi;
  assert(__real__ a[i].f == 1 && __imag__ q->f == 2 && q->c == 0);

  /* a float array accessed as complex: the layout is float[2] */
  float f[6] = {0, 1, 2, 3, 4, 5};
  _Complex float *r = (_Complex float *)f;
  assert(__real__ r[i] == 2 * i && __imag__ r[i] == 2 * i + 1);

  /* a heap object, which is an untyped byte array */
  _Complex double *h = malloc(3 * sizeof *h);
  if (!h)
    return 0;
  h[i] = 5.0 + 6.0i;
  assert(__real__ h[i] == 5 && __imag__ h[i] == 6);
  free(h);
  return 0;
}
