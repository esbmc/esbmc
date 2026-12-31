#include <assert.h>
#include <inttypes.h>

int main()
{
  imaxdiv_t r = imaxdiv(-7, 2);
  assert(r.quot == -3 && r.rem == -1);
}
