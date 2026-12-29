#include <assert.h>
#include <string.h>
#include <sys/socket.h>
struct
{
  int before;
  char b[4];
  int after;
} s = {3, "abc", 7};
int main(void)
{
  char b[1024];
  memset(b, 0, sizeof(b));
  long n = recv(3, b, sizeof(b) - 1, 0);
  // not a part of the message
  assert(b[1023] == 0);
  if (n <= 0)
    assert(b[0] == 0);

  n = recv(3, s.b, 4, 0);
  assert(s.before == 3 && s.after == 7);
  if (n < 4)
    assert(s.b[3] == 0);
}
