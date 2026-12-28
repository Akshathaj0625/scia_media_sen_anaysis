# fix_ssl.py
import ssl
import certifi
import os

# Tell Python to use certifi's certificates
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
print("SSL fixed! certifi path:", certifi.where())