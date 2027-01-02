/* C17 6.7.9p4: x has its initial value before main runs. */
#include <assert.h>
struct point { int a, b; };
extern int x;
extern struct point p;
int main(void) { assert(x == 42 && p.b == 2); }
int x = (int){42};
struct point p = (struct point){1, 2};
