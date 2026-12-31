#include <assert.h>
#include <sys/types.h>
#include <arpa/inet.h>

int main(void)
{
  assert(ntohl(htonl(0x01020304)) == 0x01020304);
  unsigned short s = htons(0x0102);
  assert(((unsigned char *)&s)[0] == 1);
}
