# Signed little-endian int64 rows (x, y, time_ns, polarity, channel).
# Color IDs are red=0, green=1, blue=2, mono=3.
std_msgs/Header header
builtin_interfaces/Time interval_start
builtin_interfaces/Time context_stamp
builtin_interfaces/Time publication_stamp
uint32 width
uint32 height
uint32 event_count
uint8[] data
