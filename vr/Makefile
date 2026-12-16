.PHONY: start usb

start: node_modules/.atlas-installed
	npm start

usb: node_modules/.atlas-installed
	npm start -- --local

node_modules/.atlas-installed: package.json package-lock.json
	npm ci --no-audit --no-fund
	touch $@
